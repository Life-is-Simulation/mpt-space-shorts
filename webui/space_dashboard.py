"""Easy Space Shorts Dashboard: select, preview, upload to YouTube, delete, and analyze batches."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import streamlit as st

import batch_runner
from app.services import video_analyzer, youtube_uploader
from app.utils import file_security
from app.utils.logging_utils import redact_secrets


def _list_batch_dirs(batches_root: Path) -> list[Path]:
    if not batches_root.exists() or not batches_root.is_dir():
        return []
    dirs = [
        p
        for p in batches_root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (
            (p / "batch_plan.json").exists() or any(c.is_dir() for c in p.iterdir())
        )
    ]
    return sorted(dirs, key=lambda p: p.name, reverse=True)


def _load_batch_entries(batch_dir: Path) -> list[dict[str, Any]]:
    plan_path = batch_dir / "batch_plan.json"
    entries: list[dict[str, Any]] = []
    if plan_path.exists():
        try:
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
            for item in payload.get("shorts") or []:
                if isinstance(item, dict):
                    item_copy = dict(item)
                    item_copy["_batch_dir"] = str(batch_dir)
                    entries.append(item_copy)
        except (OSError, json.JSONDecodeError):
            pass

    known_mp4s = {str(it.get("output_mp4", "")) for it in entries if it.get("output_mp4")}
    for sub in sorted(batch_dir.iterdir()):
        if not sub.is_dir():
            continue
        mp4 = next(sub.glob("*_final.mp4"), None) or next(sub.glob("*.mp4"), None)
        if mp4 is None or str(mp4) in known_mp4s:
            continue
        entries.append(
            {
                "video_index": len(entries) + 1,
                "topic": sub.name,
                "title": sub.name,
                "description": "",
                "tags": [],
                "narration_script": "",
                "scene_image_prompts": [],
                "nasa_search_queries": [],
                "contains_synthetic_media": False,
                "output_mp4": str(mp4),
                "_batch_dir": str(batch_dir),
                "_orphan": True,
            }
        )
    return entries


def _load_analysis_map(batch_dir: Path) -> dict[str, dict[str, Any]]:
    report_path = batch_dir / "analysis_report.json"
    if not report_path.exists():
        return {}
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for row in data.get("results") or []:
            if isinstance(row, dict) and row.get("output_mp4"):
                out[str(row["output_mp4"])] = row
        return out
    except (OSError, json.JSONDecodeError):
        return {}


def _save_updated_plan(batch_dir: Path, updated_items: list[dict[str, Any]], *, remove_paths: set[str] | None = None) -> None:
    plan_path = batch_dir / "batch_plan.json"
    if not plan_path.exists():
        return
    try:
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    shorts = list(payload.get("shorts") or [])
    by_mp4 = {str(it.get("output_mp4", "")): it for it in updated_items if it.get("output_mp4")}
    next_shorts: list[dict[str, Any]] = []
    for row in shorts:
        mp4 = str(row.get("output_mp4", ""))
        if remove_paths and mp4 in remove_paths:
            continue
        merged = dict(row)
        if mp4 in by_mp4:
            for k in (
                "title",
                "description",
                "tags",
                "contains_synthetic_media",
                "uploaded_video_id",
                "publish_at",
                "analysis_score",
                "analysis_verdict",
                "analysis_issues",
            ):
                if k in by_mp4[mp4]:
                    merged[k] = by_mp4[mp4][k]
        next_shorts.append(merged)
    payload["shorts"] = next_shorts
    plan_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def delete_selected_videos(selected_items: list[dict[str, Any]], *, batches_root: Path) -> int:
    """Safely delete selected video directories strictly inside batches_root and update batch_plan.json."""
    deleted = 0
    removed_by_batch: dict[Path, set[str]] = {}
    root_resolved = batches_root.resolve()
    for item in selected_items:
        raw_mp4 = str(item.get("output_mp4", "") or "").strip()
        if not raw_mp4:
            continue
        try:
            safe_mp4 = Path(
                file_security.resolve_path_within_directory(
                    str(root_resolved), raw_mp4, require_file=False
                )
            )
            vid_dir = safe_mp4.parent
            if vid_dir != root_resolved and vid_dir.parent != root_resolved and vid_dir.exists():
                shutil.rmtree(vid_dir, ignore_errors=False)
                deleted += 1
            elif safe_mp4.is_file():
                safe_mp4.unlink()
                deleted += 1
            batch_dir = Path(item["_batch_dir"])
            removed_by_batch.setdefault(batch_dir, set()).add(raw_mp4)
        except Exception as exc:
            st.error(redact_secrets(f"Delete failed for {raw_mp4}: {exc}"))

    for bdir, removed_set in removed_by_batch.items():
        _save_updated_plan(bdir, [], remove_paths=removed_set)
    return deleted


def upload_selected_videos(
    selected_items: list[dict[str, Any]],
    *,
    state_dir: Path,
    start_offset_hours: int,
    stagger_hours: int,
) -> list[dict[str, Any]]:
    """Upload selected non-uploaded Shorts to YouTube, persist IDs, and run post-upload analysis."""
    pending = [
        it
        for it in selected_items
        if not it.get("uploaded_video_id") and it.get("output_mp4") and Path(it["output_mp4"]).is_file()
    ]
    if not pending:
        return []

    updated = youtube_uploader.upload_daily_batch(
        batch_items=pending,
        state_dir=state_dir,
        start_offset_hours=start_offset_hours,
        stagger_hours=stagger_hours,
        force=True,
    )
    by_batch: dict[Path, list[dict[str, Any]]] = {}
    for row in updated:
        by_batch.setdefault(Path(row["_batch_dir"]), []).append(row)
    for bdir, rows in by_batch.items():
        _save_updated_plan(bdir, rows)
        video_analyzer.analyze_batch_directory(bdir, state_dir=state_dir)
    return updated


def render_space_dashboard() -> None:
    """Render the interactive batch management, YouTube uploader, deleter, and slop analyzer UI."""
    batches_root = batch_runner.DAILY_BATCHES_DIR.resolve()
    state_dir = batch_runner.STATE_DIR.resolve()
    batches_root.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    st.subheader("Space Shorts Control Center (Upload / Delete / Analyze)")
    batch_dirs = _list_batch_dirs(batches_root)

    top_cols = st.columns([2.2, 1, 1, 1])
    with top_cols[0]:
        options = ["All Batches"] + [b.name for b in batch_dirs]
        selected_batch = st.selectbox("Select Batch Folder", options=options, index=0, key="dash_batch_filter")
    with top_cols[1]:
        if st.button("Analyze Visible Videos", use_container_width=True):
            targets = batch_dirs if selected_batch == "All Batches" else [batches_root / selected_batch]
            with st.spinner("Running freeze, duplicate-frame, and AI-slop analysis..."):
                total_checked = 0
                for bdir in targets:
                    if bdir.is_dir():
                        total_checked += len(video_analyzer.analyze_batch_directory(bdir, state_dir=state_dir))
            st.success(f"Analyzed {total_checked} video(s).")
            st.rerun()
    with top_cols[2]:
        if st.button("Run Today's Batch (80s)", use_container_width=True):
            proc = subprocess.Popen(
                [sys.executable, "batch_runner.py"],
                cwd=str(batch_runner.ROOT_DIR),
                shell=False,
            )
            st.session_state["dash_bg_pid"] = proc.pid
            st.info(f"Started daily batch runner (PID {proc.pid}). Refresh periodically to inspect results.")
    with top_cols[3]:
        if st.button("Run Catch-Up Batch", use_container_width=True):
            proc = subprocess.Popen(
                [sys.executable, "batch_runner.py", "--catchup"],
                cwd=str(batch_runner.ROOT_DIR),
                shell=False,
            )
            st.session_state["dash_bg_pid"] = proc.pid
            st.info(f"Started catch-up batch runner (PID {proc.pid}).")

    target_dirs = batch_dirs if selected_batch == "All Batches" else [batches_root / selected_batch]
    all_items: list[dict[str, Any]] = []
    analysis_by_mp4: dict[str, dict[str, Any]] = {}
    for bdir in target_dirs:
        if not bdir.is_dir():
            continue
        analysis_by_mp4.update(_load_analysis_map(bdir))
        all_items.extend(_load_batch_entries(bdir))

    if not all_items:
        st.info(f"No rendered Shorts found inside {batches_root}. Run a daily or catch-up batch above.")
        return

    uploaded_count = sum(1 for it in all_items if it.get("uploaded_video_id"))
    scored_values = [
        int(analysis_by_mp4[it["output_mp4"]].get("quality_score", 0))
        for it in all_items
        if it.get("output_mp4") in analysis_by_mp4
    ]
    flagged_count = sum(
        1
        for it in all_items
        if it.get("output_mp4") in analysis_by_mp4
        and analysis_by_mp4[it["output_mp4"]].get("verdict") != "KEEP"
    )
    avg_score = round(sum(scored_values) / len(scored_values), 1) if scored_values else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Videos Found", len(all_items))
    m2.metric("Uploaded to YouTube", uploaded_count)
    m3.metric("Avg Quality Score", f"{avg_score}/100" if scored_values else "Not analyzed")
    m4.metric("Flagged / Needs Review", flagged_count)

    # Quick Selection Helpers
    sel_cols = st.columns(4)
    if sel_cols[0].button("Select Unuploaded", use_container_width=True):
        for idx, it in enumerate(all_items):
            key = f"dash_sel_{it.get('output_mp4', idx)}"
            st.session_state[key] = not bool(it.get("uploaded_video_id"))
        st.rerun()
    if sel_cols[1].button("Select Flagged / Slop", use_container_width=True):
        for idx, it in enumerate(all_items):
            key = f"dash_sel_{it.get('output_mp4', idx)}"
            rep = analysis_by_mp4.get(str(it.get("output_mp4", "")), {})
            st.session_state[key] = bool(rep and rep.get("verdict") != "KEEP")
        st.rerun()
    if sel_cols[2].button("Select All", use_container_width=True):
        for idx, it in enumerate(all_items):
            st.session_state[f"dash_sel_{it.get('output_mp4', idx)}"] = True
        st.rerun()
    if sel_cols[3].button("Clear Selection", use_container_width=True):
        for idx, it in enumerate(all_items):
            st.session_state[f"dash_sel_{it.get('output_mp4', idx)}"] = False
        st.rerun()

    st.divider()

    selected_items: list[dict[str, Any]] = []
    for idx, item in enumerate(all_items):
        mp4_str = str(item.get("output_mp4", "") or "")
        mp4_path = Path(mp4_str) if mp4_str else None
        rep = analysis_by_mp4.get(mp4_str, {})
        verdict = str(rep.get("verdict", "UNANALYZED"))
        score_txt = f"{rep.get('quality_score', '-')}/100" if rep else "-"
        yt_id = str(item.get("uploaded_video_id", "") or "")
        batch_name = Path(item["_batch_dir"]).name

        with st.container(border=True):
            row_cols = st.columns([0.45, 2.8, 1.4, 1.4])
            checked = row_cols[0].checkbox(
                "Sel",
                key=f"dash_sel_{mp4_str or idx}",
                label_visibility="collapsed",
            )
            title_val = row_cols[1].text_input(
                "Title (<= 55 chars)",
                value=str(item.get("title", "") or "")[:55],
                key=f"dash_title_{mp4_str or idx}",
            )
            item["title"] = title_val[:55]
            row_cols[1].caption(f"Batch: {batch_name} | Topic: {item.get('topic', '')}")

            if yt_id:
                row_cols[2].success(f"YT: https://youtube.com/shorts/{yt_id}")
            else:
                row_cols[2].info("Status: Local Only")

            if verdict == "KEEP":
                row_cols[3].success(f"Score {score_txt} (KEEP)")
            elif verdict == "REVIEW":
                row_cols[3].warning(f"Score {score_txt} (REVIEW)")
            elif verdict == "REGENERATE":
                row_cols[3].error(f"Score {score_txt} (SLOP)")
            else:
                row_cols[3].caption("Not Analyzed")

            if rep:
                issues = rep.get("issues") or []
                diag = (
                    f"Duration: {rep.get('duration_sec', 0)}s (VO {rep.get('voiceover_duration_sec', 0)}s) | "
                    f"FPS: {rep.get('fps', 0)} | Frozen: {rep.get('frozen_sec', 0)}s | "
                    f"Dup Frames: {int(float(rep.get('intra_duplicate_ratio', 0)) * 100)}% | "
                    f"Relevance: {int(float(rep.get('topic_relevance_score', 0)) * 100)}%"
                )
                st.caption(diag)
                if issues:
                    st.warning("Issues: " + " ; ".join(str(x) for x in issues))

            with st.expander("Preview Video & Edit Description"):
                pcols = st.columns([1, 1.4])
                if mp4_path and mp4_path.is_file():
                    pcols[0].video(str(mp4_path))
                else:
                    pcols[0].warning("MP4 file missing on disk.")
                item["description"] = pcols[1].text_area(
                    "YouTube Description",
                    value=str(item.get("description", "") or ""),
                    height=120,
                    key=f"dash_desc_{mp4_str or idx}",
                )
                item["contains_synthetic_media"] = pcols[1].checkbox(
                    "Contains Synthetic Media Disclosure",
                    value=bool(item.get("contains_synthetic_media", False)),
                    key=f"dash_synth_{mp4_str or idx}",
                )

            if checked:
                selected_items.append(item)

    st.divider()
    st.markdown(f"**Selected Videos:** `{len(selected_items)}`")
    act_cols = st.columns([1.2, 1.2, 1.2, 1.2, 1.2])
    start_hrs = int(act_cols[0].number_input("First Publish Offset (h)", min_value=1, max_value=72, value=1))
    stagger_hrs = int(act_cols[1].number_input("Stagger Between Uploads (h)", min_value=1, max_value=24, value=4))

    if act_cols[2].button("Upload Selected to YT", type="primary", use_container_width=True, disabled=not selected_items):
        try:
            with st.spinner("Uploading selected videos to YouTube and running post-upload analysis..."):
                uploaded = upload_selected_videos(
                    selected_items,
                    state_dir=state_dir,
                    start_offset_hours=start_hrs,
                    stagger_hours=stagger_hrs,
                )
            st.success(f"Uploaded and analyzed {len(uploaded)} video(s).")
            st.rerun()
        except Exception as exc:
            st.error(redact_secrets(f"YouTube upload failed: {exc}"))

    if act_cols[3].button("Analyze Selected", use_container_width=True, disabled=not selected_items):
        with st.spinner("Analyzing selected videos..."):
            reg = video_analyzer.load_hash_registry(state_dir)
            for it in selected_items:
                res = video_analyzer.analyze_short_item(it, state_dir=state_dir, prior_hashes=reg)
                it["analysis_score"] = res.quality_score
                it["analysis_verdict"] = res.verdict
                it["analysis_issues"] = res.issues
                _save_updated_plan(Path(it["_batch_dir"]), [it])
            video_analyzer.save_hash_registry(state_dir, reg)
            for bdir in {Path(it["_batch_dir"]) for it in selected_items}:
                video_analyzer.analyze_batch_directory(bdir, state_dir=state_dir)
        st.success(f"Completed analysis on {len(selected_items)} video(s).")
        st.rerun()

    if act_cols[4].button("Delete Selected", use_container_width=True, disabled=not selected_items):
        count = delete_selected_videos(selected_items, batches_root=batches_root)
        st.warning(f"Deleted {count} selected video folder(s).")
        st.rerun()
