#!/usr/bin/env python3
"""
Build deterministic, strictly speaker-disjoint and generator-disjoint validation
and held-out test manifests from local labeled anti-spoofing corpora:
  1. ASVspoof 2019 LA (D:\\SecureVoiceBank-AI\\LA\\LA):
       - la_val  (from LA dev,  attacks A01-A06, 20 human / 10 spoof speakers)
       - la_test (from LA eval, attacks A07-A19, unseen speakers & unseen generators)
  2. ASVspoof 2021 DF pilot (D:\\SecureVoiceBank-eval\\pilot + frozen.json):
       - df21_val  (50% of speakers, strictly disjoint from df21_test)
       - df21_test (50% of speakers, strictly held out for final test)

Also checks if workspace data/{train,val,test}/{ai,human} exists.
Writes WAV clips (~12-16s continuous speech with natural 0.35s pauses) and
manifest JSON to demo_output/eval/ (git-ignored).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "demo_output" / "eval"
CLIPS_DIR = OUT_DIR / "clips"

LA_ROOT = Path(r"D:\SecureVoiceBank-AI\LA\LA")
DF_ROOT = Path(r"D:\SecureVoiceBank-eval")
SR = 16000
PAUSE = np.zeros(int(SR * 0.35), dtype=np.float32)


def _concat_to_duration(arrays: list[np.ndarray], target_s: float = 14.0) -> np.ndarray:
    parts: list[np.ndarray] = []
    total = 0
    target_n = int(SR * target_s)
    for arr in arrays:
        a = np.asarray(arr, dtype=np.float32).reshape(-1)
        if len(a) == 0:
            continue
        parts.append(a)
        total += len(a)
        if total >= target_n:
            break
        parts.append(PAUSE)
        total += len(PAUSE)
    if not parts:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(parts)[: int(SR * (target_s + 2.0))]


def build_la_split(split_name: str, proto_file: str, flac_subdir: str, n_human: int, n_ai: int) -> list[dict]:
    proto = LA_ROOT / "ASVspoof2019_LA_cm_protocols" / proto_file
    fdir = LA_ROOT / flac_subdir
    if not proto.exists() or not fdir.exists():
        return []

    by_human: dict[str, list[Path]] = collections.defaultdict(list)
    by_ai: dict[tuple[str, str], list[Path]] = collections.defaultdict(list)  # (attack, speaker)

    for line in proto.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        spk, utt, _, atk, lab = parts[:5]
        p = fdir / f"{utt}.flac"
        if not p.exists():
            continue
        if lab == "bonafide":
            by_human[spk].append(p)
        elif lab == "spoof":
            by_ai[(atk, spk)].append(p)

    records: list[dict] = []
    out_sub = CLIPS_DIR / split_name
    out_sub.mkdir(parents=True, exist_ok=True)

    # Human streams: one per distinct speaker
    for idx, spk in enumerate(sorted(by_human.keys())[:n_human]):
        arrs = []
        utts = []
        total = 0
        for p in by_human[spk]:
            x, sr = sf.read(str(p), dtype="float32")
            assert sr == SR
            arrs.append(x)
            utts.append(p.stem)
            total += len(x)
            if total >= SR * 14:
                break
        wav = _concat_to_duration(arrs, target_s=14.0)
        wav_path = out_sub / f"human_{idx:02d}_{spk}.wav"
        sf.write(str(wav_path), wav, SR, subtype="FLOAT")
        records.append({
            "id": f"{split_name}_human_{idx:02d}",
            "split": split_name,
            "corpus": "asvspoof2019_la",
            "label": "human",
            "speaker_id": spk,
            "attack_id": "bonafide",
            "codec": "flac_16k",
            "duration_s": round(len(wav) / SR, 2),
            "path": str(wav_path),
            "utterances": utts,
        })

    # AI streams: round-robin across attacks to guarantee full attack diversity
    attacks = sorted({atk for atk, _ in by_ai.keys()})
    by_atk_spks = {atk: sorted([spk for a, spk in by_ai.keys() if a == atk]) for atk in attacks}
    atk_cursor = {atk: 0 for atk in attacks}
    picked = 0
    while picked < n_ai:
        progressed = False
        for atk in attacks:
            if picked >= n_ai:
                break
            spks = by_atk_spks[atk]
            c = atk_cursor[atk]
            if c >= len(spks):
                continue
            spk = spks[c]
            atk_cursor[atk] = c + 1
            progressed = True
            arrs = []
            utts = []
            total = 0
            for p in by_ai[(atk, spk)]:
                x, sr = sf.read(str(p), dtype="float32")
                assert sr == SR
                arrs.append(x)
                utts.append(p.stem)
                total += len(x)
                if total >= SR * 14:
                    break
            wav = _concat_to_duration(arrs, target_s=14.0)
            if len(wav) < SR * 6:
                continue
            wav_path = out_sub / f"ai_{picked:02d}_{atk}_{spk}.wav"
            sf.write(str(wav_path), wav, SR, subtype="FLOAT")
            records.append({
                "id": f"{split_name}_ai_{picked:02d}",
                "split": split_name,
                "corpus": "asvspoof2019_la",
                "label": "ai",
                "speaker_id": spk,
                "attack_id": atk,
                "codec": "flac_16k",
                "duration_s": round(len(wav) / SR, 2),
                "path": str(wav_path),
                "utterances": utts,
            })
            picked += 1
        if not progressed:
            break

    return records


def build_df21_splits() -> tuple[list[dict], list[dict]]:
    frozen_p = DF_ROOT / "frozen.json"
    pilot_dir = DF_ROOT / "pilot"
    if not frozen_p.exists() or not pilot_dir.exists():
        return [], []

    frozen = json.loads(frozen_p.read_text())
    present = [r for r in frozen if (pilot_dir / f"{r['utterance_id']}.npy").exists()]

    # Partition speakers strictly 50/50 (alternating sorted speakers with >= 5s bonafide
    # so both val and test get balanced human speakers & zero speaker leakage!)
    human_by_spk: dict[str, list[dict]] = collections.defaultdict(list)
    ai_by_spk: dict[str, list[dict]] = collections.defaultdict(list)
    for r in present:
        if r["label"] == 0:
            human_by_spk[r["speaker_id"]].append(r)
        else:
            ai_by_spk[r["speaker_id"]].append(r)

    all_spks = sorted(set(human_by_spk.keys()) | set(ai_by_spk.keys()))
    # Sort human-bearing speakers by total human duration descending for balanced alternating split
    h_spks = sorted(human_by_spk.keys(), key=lambda s: -sum(r["duration"] for r in human_by_spk[s]))
    val_spks: set[str] = set()
    test_spks: set[str] = set()
    for i, s in enumerate(h_spks):
        if i % 2 == 0:
            val_spks.add(s)
        else:
            test_spks.add(s)
    rem_spks = [s for s in all_spks if s not in val_spks and s not in test_spks]
    for i, s in enumerate(rem_spks):
        if i % 2 == 0:
            val_spks.add(s)
        else:
            test_spks.add(s)

    assert len(val_spks & test_spks) == 0, "Speaker leakage in DF21 split!"

    def _build_one(split_name: str, allowed_spks: set[str], max_ai: int = 20) -> list[dict]:
        out_sub = CLIPS_DIR / split_name
        out_sub.mkdir(parents=True, exist_ok=True)
        recs: list[dict] = []

        # Human streams: combine utterances per speaker where total >= 6.0s
        h_idx = 0
        for spk in sorted(allowed_spks):
            items = sorted(human_by_spk.get(spk, []), key=lambda r: -r["duration"])
            total_dur = sum(r["duration"] for r in items)
            if total_dur < 6.0:
                continue
            arrs = [np.load(pilot_dir / f"{r['utterance_id']}.npy") for r in items]
            wav = _concat_to_duration(arrs, target_s=14.0)
            if len(wav) < int(SR * 5.0):
                continue
            wav_path = out_sub / f"human_{h_idx:02d}_{spk}.wav"
            sf.write(str(wav_path), wav, SR, subtype="FLOAT")
            recs.append({
                "id": f"{split_name}_human_{h_idx:02d}",
                "split": split_name,
                "corpus": "asvspoof2021_df",
                "label": "human",
                "speaker_id": spk,
                "attack_id": "bonafide",
                "codec": ",".join(sorted({r["codec"] for r in items})),
                "source": ",".join(sorted({r["source"] for r in items})),
                "duration_s": round(len(wav) / SR, 2),
                "path": str(wav_path),
                "utterances": [r["utterance_id"] for r in items],
            })
            h_idx += 1

        # AI streams: one per speaker across diverse vocoders/codecs, >= 10s
        a_idx = 0
        for spk in sorted(allowed_spks):
            if a_idx >= max_ai:
                break
            items = sorted(ai_by_spk.get(spk, []), key=lambda r: -r["duration"])
            if sum(r["duration"] for r in items) < 8.0:
                continue
            # Prefer neural vocoders first for hard realistic evaluation
            items.sort(key=lambda r: (0 if "neural" in r["vocoder"] else 1, -r["duration"]))
            chosen = []
            tot = 0.0
            for r in items:
                chosen.append(r)
                tot += r["duration"]
                if tot >= 14.0:
                    break
            arrs = [np.load(pilot_dir / f"{r['utterance_id']}.npy") for r in chosen]
            wav = _concat_to_duration(arrs, target_s=14.0)
            if len(wav) < int(SR * 6.0):
                continue
            wav_path = out_sub / f"ai_{a_idx:02d}_{spk}.wav"
            sf.write(str(wav_path), wav, SR, subtype="FLOAT")
            recs.append({
                "id": f"{split_name}_ai_{a_idx:02d}",
                "split": split_name,
                "corpus": "asvspoof2021_df",
                "label": "ai",
                "speaker_id": spk,
                "attack_id": ",".join(sorted({r["vocoder"] for r in chosen})),
                "codec": ",".join(sorted({r["codec"] for r in chosen})),
                "source": ",".join(sorted({r["source"] for r in chosen})),
                "duration_s": round(len(wav) / SR, 2),
                "path": str(wav_path),
                "utterances": [r["utterance_id"] for r in chosen],
            })
            a_idx += 1

        return recs

    return _build_one("df21_val", val_spks, max_ai=20), _build_one("df21_test", test_spks, max_ai=20)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    la_val = build_la_split("la_val", "ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev/flac", n_human=20, n_ai=20)
    la_test = build_la_split("la_test", "ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval/flac", n_human=30, n_ai=30)
    df21_val, df21_test = build_df21_splits()

    # Leakage assertions
    la_val_spks = {r["speaker_id"] for r in la_val}
    la_test_spks = {r["speaker_id"] for r in la_test}
    la_val_atks = {r["attack_id"] for r in la_val if r["label"] == "ai"}
    la_test_atks = {r["attack_id"] for r in la_test if r["label"] == "ai"}
    assert len(la_val_spks & la_test_spks) == 0, "LA speaker leakage!"
    assert len(la_val_atks & la_test_atks) == 0, "LA attack leakage!"

    df_val_spks = {r["speaker_id"] for r in df21_val}
    df_test_spks = {r["speaker_id"] for r in df21_test}
    assert len(df_val_spks & df_test_spks) == 0, "DF21 speaker leakage!"

    manifest = {
        "repo_data_dir_exists": (ROOT / "data").exists(),
        "splits": {
            "la_val": la_val,
            "la_test": la_test,
            "df21_val": df21_val,
            "df21_test": df21_test,
        },
        "leakage_checks": {
            "la_val_vs_test_speaker_overlap": len(la_val_spks & la_test_spks),
            "la_val_vs_test_attack_overlap": len(la_val_atks & la_test_atks),
            "df21_val_vs_test_speaker_overlap": len(df_val_spks & df_test_spks),
        },
    }
    out_path = OUT_DIR / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2))
    for name, items in manifest["splits"].items():
        nh = sum(1 for r in items if r["label"] == "human")
        na = sum(1 for r in items if r["label"] == "ai")
        spks = len({r["speaker_id"] for r in items})
        print(f"Split {name:10s}: human={nh:2d}, ai={na:2d}, total={len(items):2d}, unique_speakers={spks}")
    print("Leakage checks:", manifest["leakage_checks"])
    print(f"Saved manifest -> {out_path}")


if __name__ == "__main__":
    main()
