"""CLI entry point for Twin-2K-500 standard deviation ratio experiments."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .constants import DEFAULT_VLLM_ENDPOINT, RUNS_DIR, STUDIES
from .evaluate import golden_human_roundtrip_check, score_study_run
from .fetch_data import fetch_all
from .finetune_data import prepare_finetune_bundle
from .finetune_eval import generate_finetune_eval_report
from .metrics import verify_upstream_baselines
from .prompts import build_study_prompts, count_chat_tokens, load_full_personas
from .report_fig17 import generate_fig17_reports
from .runner import load_target_pids_by_study, run_studies


def resolve_studies(study: str | None, all_studies: bool) -> list[str]:
    if all_studies:
        return list(STUDIES)
    if study:
        if study not in STUDIES:
            raise SystemExit(f"Unknown study '{study}'. Choose from: {', '.join(STUDIES)}")
        return [study]
    raise SystemExit("Specify --study <name> or --all-studies")


def cmd_fetch(args: argparse.Namespace) -> int:
    studies = resolve_studies(args.study, args.all_studies)
    fetch_all(studies, force=args.force)
    return 0


def cmd_verify_baselines(args: argparse.Namespace) -> int:
    studies = list(STUDIES) if args.all_studies else ([args.study] if args.study else list(STUDIES))
    res = verify_upstream_baselines(studies=studies)
    print(f"Studies checked: {len(res['studies_checked'])} | Matched CSV rows: {res['matched_rows']}")
    print("Cross-study mean SD ratio by published model:")
    for s in res["model_summaries"]:
        print(f"  {s['model']:20s} T={s['temperature']:<4} outcomes={s['n_outcomes']:<4} mean_sd_ratio={s['mean_sd_ratio']:.6f}")
    df = res["rows"]
    if "targeting_fairness" in studies:
        tf = df[df["study"] == "targeting_fairness"]
        print("\ntargeting_fairness (fair1):")
        for _, r in tf.iterrows():
            print(
                f"  {r['model']:20s} T={r['temperature']:<4} n={int(r['paired_n'])} "
                f"human_sd={r['human_sd']:.6f} twin_sd={r['twin_sd']:.6f} sd_ratio={r['sd_ratio']:.6f}"
            )
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    from .parse_and_impute import iter_non_descriptive_questions

    studies = resolve_studies(args.study, args.all_studies)
    personas = load_full_personas()
    total_rows = 0
    global_max_tok = 0
    golden_failures: list[str] = []
    golden_ok_outcomes = 0

    for study in studies:
        cfg, recs = build_study_prompts(study, personas=personas)
        toks = count_chat_tokens(recs, enable_thinking=args.enable_thinking)
        total_rows += len(recs)
        global_max_tok = max(global_max_tok, max(toks) if toks else 0)
        q_counts: dict[int, int] = {}
        q_align_mismatches = 0
        for r in recs:
            q_counts[len(r.question_keys)] = q_counts.get(len(r.question_keys), 0) + 1
            sj = json.loads(r.survey_json_raw)
            if len(iter_non_descriptive_questions(sj)) != len(r.question_keys):
                q_align_mismatches += 1
        print(
            f"[{study}] matched_pids={len(recs)} | q_align_err={q_align_mismatches} | q_counts={len(q_counts)} variants | "
            f"prompt_tokens min={min(toks)} max={max(toks)} mean={np.mean(toks):.1f} | "
            f"T={cfg.temperature} max_tokens={cfg.max_tokens} include_reasoning={cfg.include_reasoning}",
            flush=True,
        )
        if q_align_mismatches > 0:
            golden_failures.append(f"{study}: q_align_mismatches={q_align_mismatches}")
        if args.golden_check:
            g = golden_human_roundtrip_check(study)
            for out in g["outcomes"]:
                if out["paired_n"] == 0 and np.isnan(out["sd_ratio"]):
                    print(f"  [golden_roundtrip] {out['outcome']}: paired_n=0 (skipped without external judge)")
                    continue
                golden_ok_outcomes += 1
                ok = np.isclose(out["sd_ratio"], 1.0, atol=1e-6)
                print(
                    f"  [golden_roundtrip] {out['outcome']}: paired_n={out['paired_n']}/{g['expected_n']} "
                    f"human_sd={out['human_sd']:.6f} twin_sd={out['twin_sd']:.6f} sd_ratio={out['sd_ratio']:.6f}",
                    flush=True,
                )
                if not ok:
                    golden_failures.append(f"{study}/{out['outcome']}: sd_ratio={out['sd_ratio']}")

    print(f"\nPreflight summary: total_surveys={total_rows} | global_max_prompt_tokens={global_max_tok}")
    if args.golden_check:
        print(f"Golden round-trip passed outcomes: {golden_ok_outcomes} | failures: {len(golden_failures)}")
    if golden_failures:
        raise RuntimeError(f"Preflight failures: {golden_failures}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from pathlib import Path

    pids_by_study = load_target_pids_by_study(Path(args.pids_file)) if args.pids_file else None
    if args.all_studies:
        studies = list(STUDIES)
    elif args.study:
        studies = resolve_studies(args.study, False)
    elif pids_by_study:
        studies = [s for s in STUDIES if s in pids_by_study]
    else:
        raise SystemExit("Specify --study <name>, --all-studies, or --pids-file <manifest.json>")

    summaries = run_studies(
        run_name=args.run,
        studies=studies,
        endpoint=args.endpoint,
        model_id=args.model,
        concurrency=args.concurrency,
        enable_thinking=args.enable_thinking,
        temperature_override=args.temperature,
        seed=args.seed,
        max_tokens_override=args.max_tokens,
        limit=args.limit,
        force=args.force,
        retry_failed=args.retry_failed,
        pids_by_study=pids_by_study,
        prompt_variant=args.prompt_variant,
        json_object=args.json_object,
    )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    from pathlib import Path

    pids_by_study = load_target_pids_by_study(Path(args.pids_file)) if args.pids_file else None
    if args.all_studies:
        studies = list(STUDIES)
    elif args.study:
        studies = resolve_studies(args.study, False)
    elif pids_by_study:
        studies = [s for s in STUDIES if s in pids_by_study]
    else:
        raise SystemExit("Specify --study <name>, --all-studies, or --pids-file <manifest.json>")

    reports = []
    all_ratios: list[float] = []
    for study in studies:
        tpids = set(pids_by_study[study]) if (pids_by_study and study in pids_by_study) else None
        rep = score_study_run(
            args.run,
            study,
            completed_only=args.completed_only,
            target_pids=tpids,
        )
        reports.append(rep)
        print(
            f"\n=== {study} (run={args.run}) ===\n"
            f"Expected={rep['expected_n']} | Succeeded={rep['succeeded_n']} | Status={rep['status_counts']}"
        )
        for out in rep["qwen_outcomes"]:
            if not np.isnan(out["sd_ratio"]):
                all_ratios.append(float(out["sd_ratio"]))
            print(
                f"  Qwen3.5-9B | {out['outcome']:20s} | paired_n={out['paired_n']} | "
                f"human_sd={out['human_sd']:.6f} | qwen_sd={out['twin_sd']:.6f} | "
                f"sd_ratio={out['sd_ratio']:.6f} | r={out['pearson_r']:.4f}"
            )
        if rep["extra"]:
            print(f"  Extra: {rep['extra']}")
        print("  Baselines:")
        for b in rep["baselines"]:
            print(
                f"    {b['model']:20s} T={b['temperature']:<4} | {b['outcome']:12s} | "
                f"full(n={b['full_paired_n']}, ratio={b['full_sd_ratio']:.6f}) | "
                f"matched(n={b['matched_paired_n']}, ratio={b['matched_sd_ratio']:.6f})"
            )

    if len(studies) > 1 and all_ratios:
        agg = {
            "run_name": args.run,
            "n_studies": len(studies),
            "n_outcomes": len(all_ratios),
            "mean_sd_ratio": float(np.mean(all_ratios)),
        }
        out_agg = RUNS_DIR / args.run / "cross_study_summary.json"
        out_agg.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
        print(f"\nCross-study Qwen3.5-9B mean SD ratio ({len(all_ratios)} outcomes): {agg['mean_sd_ratio']:.6f}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from pathlib import Path

    out_dir = Path(args.out_dir) if args.out_dir else None
    rep = generate_fig17_reports(args.run, out_dir=out_dir)
    print("Figure 17 cross-study model summary:")
    for row in rep["summary"]:
        print(
            f"  {row['model']:30s} | n={row['n_outcomes']:<3} | "
            f"sd_ratio={row['sd_ratio_mean']:.6f} (common162={row['sd_ratio_mean_common162']:.6f}) | "
            f"fisher_r={row['fisher_z_r_weighted']:.4f} | acc={row['accuracy_mean']:.4f}"
        )
    print(f"Wrote reports to: {rep['summary_csv']}")
    return 0


def cmd_prepare_finetune(args: argparse.Namespace) -> int:
    from pathlib import Path

    manifest_out = Path(args.manifest_out) if args.manifest_out else None
    out_dir = Path(args.out_dir) if args.out_dir else None
    res = prepare_finetune_bundle(
        manifest_out=manifest_out,
        out_dir=out_dir,
        seed=args.seed,
        n_train=args.n_train,
        n_val=args.n_val,
        n_eval_per_study=args.n_eval,
        count_tokens=not args.no_token_count,
    )
    m = res["manifest"]
    print(f"Wrote split manifest: {res['manifest_path']}")
    print(f"Train={m['train_n']} Val={m['val_n']} (zero-overlap pool={m['zero_overlap_pool_n']})")
    for st, info in m["eval_studies"].items():
        print(
            f"  {st:26s} | sample={info['sample_n']} | "
            f"cached_qwen_orig={info['cached_qwen_orig_n']} | pending={info['pending_qwen_orig_n']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m twin500_sd", description="Twin-2K-500 SD ratio replication")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Download upstream repo and Twin-2K-500 datasets")
    p_fetch.add_argument("--study", help="Single study name")
    p_fetch.add_argument("--all-studies", action="store_true", help="Download all 19 studies")
    p_fetch.add_argument("--force", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch)

    p_vb = sub.add_parser("verify-baselines", help="Verify published SD baselines from upstream results/")
    p_vb.add_argument("--study")
    p_vb.add_argument("--all-studies", action="store_true")
    p_vb.set_defaults(func=cmd_verify_baselines)

    p_pre = sub.add_parser("preflight", help="Check PID alignment, prompt token lengths, and optional golden check")
    p_pre.add_argument("--study")
    p_pre.add_argument("--all-studies", action="store_true")
    p_pre.add_argument("--enable-thinking", action="store_true")
    p_pre.add_argument("--golden-check", action="store_true")
    p_pre.set_defaults(func=cmd_preflight)

    p_run = sub.add_parser("run", help="Run resumable Qwen inference via local vLLM")
    p_run.add_argument("--run", required=True, help="Run name under ref/twin500_sd/runs/")
    p_run.add_argument("--study")
    p_run.add_argument("--all-studies", action="store_true")
    p_run.add_argument("--endpoint", default=DEFAULT_VLLM_ENDPOINT)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--pids-file", default=None)
    p_run.add_argument("--prompt-variant", default="default", choices=["default", "ft_json_reminder"])
    p_run.add_argument("--json-object", action="store_true")
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--enable-thinking", action="store_true")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--temperature", type=float, default=None)
    p_run.add_argument("--max-tokens", type=int, default=None)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--retry-failed", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_sc = sub.add_parser("score", help="Impute answers, run mega_study_evaluation, and compute SD ratios")
    p_sc.add_argument("--run", required=True)
    p_sc.add_argument("--study")
    p_sc.add_argument("--all-studies", action="store_true")
    p_sc.add_argument("--completed-only", action="store_true", help="Score only completed twin surveys in a frozen partial run")
    p_sc.add_argument("--pids-file", default=None)
    p_sc.set_defaults(func=cmd_score)

    p_rep = sub.add_parser("report", help="Generate Figure 17 comparison CSVs and experiment metadata")
    p_rep.add_argument("--run", required=True)
    p_rep.add_argument("--out-dir", default=None)
    p_rep.set_defaults(func=cmd_report)

    p_pft = sub.add_parser("prepare-finetune", help="Build zero-leakage train/val/eval splits and SFT JSONL datasets")
    p_pft.add_argument("--manifest-out", default=None)
    p_pft.add_argument("--out-dir", default=None)
    p_pft.add_argument("--seed", type=int, default=42)
    p_pft.add_argument("--n-train", type=int, default=64)
    p_pft.add_argument("--n-val", type=int, default=8)
    p_pft.add_argument("--n-eval", type=int, default=100)
    p_pft.add_argument("--no-token-count", action="store_true")
    p_pft.set_defaults(func=cmd_prepare_finetune)

    p_ftr = sub.add_parser("finetune-report", help="Generate Mini Figure 17, variance decomposition, and bootstrap CIs")
    p_ftr.add_argument("--orig-run", required=True)
    p_ftr.add_argument("--ft-run", required=True)
    p_ftr.add_argument("--ft-jsonfmt-run", default=None)
    p_ftr.add_argument("--manifest", required=True)
    p_ftr.add_argument("--out-dir", required=True)
    p_ftr.add_argument("--adapter-alias", default="qwen3.5-9b-twin500-ft64")
    p_ftr.add_argument("--n-boot", type=int, default=2000)
    p_ftr.set_defaults(func=cmd_finetune_report)

    return p


def cmd_finetune_report(args: argparse.Namespace) -> int:
    from pathlib import Path

    rep = generate_finetune_eval_report(
        orig_run=args.orig_run,
        ft_run=args.ft_run,
        manifest_path=Path(args.manifest),
        out_dir=Path(args.out_dir),
        ft_jsonfmt_run=args.ft_jsonfmt_run,
        adapter_alias=args.adapter_alias,
        n_boot=args.n_boot,
    )
    print("Mini Figure 17 model summary:")
    for r in rep["summary"]:
        print(
            f"  {r['model']:28s} | n={r['n_outcomes']:<2} | sd_ratio={r['sd_ratio_mean']:.4f} "
            f"[{r['sd_ratio_ci95_low']:.4f},{r['sd_ratio_ci95_high']:.4f}] | "
            f"within_sd={r['within_sd_ratio_mean']:.4f} | r={r['fisher_z_r_weighted']:.4f} | acc={r['accuracy_mean']:.4f}"
        )
    print(f"Wrote reports to: {rep['summary_csv']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
