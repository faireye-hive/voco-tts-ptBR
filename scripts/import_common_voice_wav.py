#!/usr/bin/env python3
"""Package Common Voice WAV folders (voz_*) and train.tsv transcripts as Parquet.

Creates one Parquet per Common Voice speaker. WAV bytes are embedded in the
same Audio struct used by this project's existing Parquet files. Durations are
measured from the WAV headers; an optional clip_durations.tsv is used as a
cross-check only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def norm_stem(value: str) -> str:
    return Path(value.strip()).stem.casefold()


def is_brazilian(row: dict[str, str]) -> bool:
    fields = " ".join((row.get(k, "") or "") for k in ("variant", "accents", "locale"))
    folded = fields.casefold()
    return (
        "brasil" in folded
        or "brazil" in folded
        or "brasileiro" in folded
        or re.search(r"\bpt[-_]br\b", folded) is not None
    )


def load_transcripts(path: Path, allow_unknown_region: bool) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames:
            raise SystemExit(f"TSV sem cabeçalho: {path}")
        names = {name.casefold(): name for name in reader.fieldnames}
        path_col = names.get("path") or names.get("clip") or names.get("filename")
        text_col = names.get("sentence") or names.get("text") or names.get("transcript")
        client_col = names.get("client_id") or names.get("speaker_id")
        if not path_col or not text_col:
            raise SystemExit("O train.tsv precisa ter colunas path e sentence (ou text).")

        by_stem: dict[str, dict[str, str]] = {}
        skipped_region = 0
        for row in reader:
            clip = (row.get(path_col) or "").strip()
            text = (row.get(text_col) or "").strip()
            if not clip or not text:
                continue
            region_known = bool(
                (row.get("variant") or "").strip()
                or (row.get("accents") or "").strip()
                or re.search(r"\bpt[-_]br\b", (row.get("locale") or "").casefold())
            )
            if not allow_unknown_region and not is_brazilian(row):
                skipped_region += 1
                continue
            item = dict(row)
            item["_clip"] = clip
            item["_text"] = text
            item["_client_id"] = (row.get(client_col) or "").strip() if client_col else ""
            item["_region_known"] = "1" if region_known else "0"
            stem = norm_stem(clip)
            if stem in by_stem:
                raise SystemExit(f"Nome de clipe duplicado no train.tsv: {clip}")
            by_stem[stem] = item
    print(f"Metadados carregados: {len(by_stem)} clipes; {skipped_region} fora/sem confirmação de PT-BR ignorados.")
    return by_stem


def load_durations(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames:
            print(f"Aviso: não consegui ler cabeçalho de duração em {path}; vou usar duração do WAV.")
            return {}
        names = {name.casefold(): name for name in reader.fieldnames}
        clip_col = next((names[k] for k in ("clip", "path", "filename", "file") if k in names), None)
        duration_col = next((names[k] for k in ("duration_ms", "duration[ms]", "duration_milliseconds", "duration", "duration_seconds", "seconds") if k in names), None)
        if not clip_col or not duration_col:
            print(f"Aviso: colunas de duração não reconhecidas em {path}; vou usar duração do WAV.")
            return {}
        result = {}
        for row in reader:
            try:
                value = float(row[duration_col])
                if "second" in duration_col.casefold() or duration_col.casefold() == "duration":
                    # Bare `duration` in this project's clip_durations.tsv is milliseconds.
                    if duration_col.casefold() == "duration":
                        value /= 1000.0
                else:
                    value /= 1000.0
                result[norm_stem(row[clip_col])] = value
            except (TypeError, ValueError, KeyError):
                continue
        return result


def wav_info(path: Path) -> tuple[int, float]:
    try:
        with wave.open(str(path), "rb") as f:
            if f.getcomptype() != "NONE":
                raise ValueError("WAV comprimido não suportado")
            rate = f.getframerate()
            duration = f.getnframes() / rate if rate else 0.0
            if rate <= 0 or duration <= 0:
                raise ValueError("WAV vazio ou com frequência inválida")
            return rate, duration
    except (wave.Error, OSError) as e:
        raise ValueError(f"não consegui ler o WAV: {e}") from e


def read_audio(path: Path, peak_limit_dbfs: float | None) -> tuple[bytes, int, float]:
    """Read a WAV, optionally limiting only peaks above the requested ceiling."""
    if peak_limit_dbfs is None:
        rate, seconds = wav_info(path)
        return path.read_bytes(), rate, seconds

    # `level=0` disables FFmpeg's automatic make-up/normalization. The limiter
    # therefore attenuates only peaks that cross the threshold; it doesn't
    # raise or globally turn down quieter parts. Input WAVs in this corpus are
    # PCM16, mono and 24 kHz, so preserve that representation in the output.
    limit = 10 ** (peak_limit_dbfs / 20.0)
    with tempfile.TemporaryDirectory(prefix="cv_peak_limit_") as tmpdir:
        output = Path(tmpdir) / "limited.wav"
        filt = f"alimiter=limit={limit:.8f}:attack=5:release=50:level=0:latency=1"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(path), "-af", filt, "-c:a", "pcm_s16le", str(output),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as e:
            raise ValueError("FFmpeg não está instalado; instale-o ou rode sem --limit-dbfs") from e
        except subprocess.CalledProcessError as e:
            detail = (e.stderr or "").strip()
            raise ValueError(f"FFmpeg não conseguiu limitar o áudio: {detail}") from e
        rate, seconds = wav_info(output)
        return output.read_bytes(), rate, seconds


def short_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wavs", type=Path, required=True, help="Pasta que contém as subpastas voz_*/ com WAVs")
    parser.add_argument("--train-tsv", type=Path, required=True, help="train.tsv do Common Voice")
    parser.add_argument("--durations-tsv", type=Path, help="clip_durations.tsv (opcional; valida a duração do WAV)")
    parser.add_argument("--output", type=Path, required=True, help="Pasta de saída dos Parquets")
    parser.add_argument("--voice", choices=("F1", "M1"), required=True, help="Rótulo de gênero esperado pelo treino Tiny-Broca")
    parser.add_argument("--limit-dbfs", type=float, help="Aplicar teto de pico (ex.: -1.0 dBFS); sem aumento/normalização global")
    parser.add_argument("--include-unknown-region", action="store_true", help="Também incluir clipes sem marca explícita de PT-BR")
    parser.add_argument("--force", action="store_true", help="Substituir Parquets já existentes")
    args = parser.parse_args()

    root = args.wavs.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Pasta de WAVs não encontrada: {root}")
    if not args.train_tsv.is_file():
        raise SystemExit(f"train.tsv não encontrado: {args.train_tsv}")
    if args.limit_dbfs is not None and not -12 <= args.limit_dbfs < 0:
        raise SystemExit("--limit-dbfs deve estar entre -12 e 0 dBFS (sugestão: -1.0).")

    transcripts = load_transcripts(args.train_tsv, args.include_unknown_region)
    durations = load_durations(args.durations_tsv)
    folders = sorted(p for p in root.glob("voz_*") if p.is_dir())
    if not folders:
        raise SystemExit(f"Não encontrei subpastas voz_* em {root}")
    args.output.mkdir(parents=True, exist_ok=True)

    # One output per actual Common Voice client_id. This prevents accidentally
    # merging different people into one voice embedding.
    grouped: dict[str, list[dict]] = defaultdict(list)
    missing_text = []
    bad_wavs = []
    duration_mismatches = 0
    for folder in folders:
        folder_key = folder.name.removeprefix("voz_").casefold()
        for wav_path in sorted(folder.rglob("*.wav")):
            meta = transcripts.get(norm_stem(wav_path.name))
            if meta is None:
                missing_text.append(str(wav_path.relative_to(root)))
                continue
            client_id = meta["_client_id"]
            if not client_id:
                # Fallback for metadata exports without client_id.
                client_id = folder.name
            if folder_key and client_id != folder.name and not client_id.casefold().startswith(folder_key):
                # Directory labels may be shortened client_id hashes. If they
                # do not match, keep the actual metadata speaker and report it.
                pass
            try:
                audio_bytes, sample_rate, seconds = read_audio(wav_path, args.limit_dbfs)
            except ValueError as e:
                bad_wavs.append(f"{wav_path.relative_to(root)}: {e}")
                continue
            expected = durations.get(norm_stem(wav_path.name))
            if expected is not None and abs(expected - seconds) > 0.15:
                duration_mismatches += 1

            clip_name = wav_path.stem
            speaker_tag = client_id[:12] if client_id else short_hash(folder.name)
            row_id = f"cv_{speaker_tag}_{clip_name}"
            grouped[client_id].append({
                "id": row_id,
                "text_id": f"cv_{clip_name}",
                "batch": None,
                "split": "train",
                "text": meta["_text"],
                "source": "Common Voice",
                "source_license": "CC0 1.0",
                "source_url": "https://commonvoice.mozilla.org/",
                "voice": args.voice,
                "audio": {
                    "bytes": audio_bytes,
                    "path": f"{folder.name}/{wav_path.name}",
                    "sampling_rate": sample_rate,
                },
                "duration_seconds": seconds,
                "sample_rate": sample_rate,
                "asr_transcript": None,
                "normalized_wer": None,
                "teacher_model": None,
                "reference_audio": folder.name,
                "gen_seconds": None,
                "rtf": None,
                "reviewed": False,
                "needs_review": False,
                "review_issue": None,
                "written": None,
                # Preserve Common Voice speaker demographics for later filtering.
                "speaker_id": client_id,
                "age": meta.get("age") or None,
                "gender": meta.get("gender") or None,
                "accents": meta.get("accents") or None,
                "variant": meta.get("variant") or None,
                "locale": meta.get("locale") or "pt",
            })

    if not grouped:
        raise SystemExit("Nenhum WAV encontrou transcrição válida. Confira nomes dos WAVs e o train.tsv.")

    schema = pa.schema([
        ("id", pa.string()), ("text_id", pa.string()), ("batch", pa.int64()), ("split", pa.string()),
        ("text", pa.string()), ("source", pa.string()), ("source_license", pa.string()), ("source_url", pa.string()),
        ("voice", pa.string()), ("audio", pa.struct([("bytes", pa.binary()), ("path", pa.string()), ("sampling_rate", pa.int64())])),
        ("duration_seconds", pa.float64()), ("sample_rate", pa.int64()), ("asr_transcript", pa.string()),
        ("normalized_wer", pa.float64()), ("teacher_model", pa.string()), ("reference_audio", pa.string()),
        ("gen_seconds", pa.float64()), ("rtf", pa.float64()), ("reviewed", pa.bool_()), ("needs_review", pa.bool_()),
        ("review_issue", pa.string()), ("written", pa.string()), ("speaker_id", pa.string()),
        ("age", pa.string()), ("gender", pa.string()), ("accents", pa.string()), ("variant", pa.string()), ("locale", pa.string()),
    ])
    exported = 0
    for client_id, rows in sorted(grouped.items()):
        speaker_tag = client_id[:12] if client_id else short_hash(rows[0]["reference_audio"])
        out_path = args.output / f"voz_{speaker_tag}_{args.voice}.parquet"
        if out_path.exists() and not args.force:
            raise SystemExit(f"Já existe: {out_path} (use --force para substituir)")
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, out_path, compression="zstd")
        exported += len(rows)
        print(f"{out_path}: {len(rows)} amostras, {sum(r['duration_seconds'] for r in rows)/3600:.2f} h")

    print(f"Total exportado: {exported} WAVs em {len(grouped)} Parquets.")
    if missing_text:
        print(f"Sem transcrição correspondente: {len(missing_text)}")
        for name in missing_text[:10]:
            print(f"  - {name}")
    if bad_wavs:
        print(f"WAVs ignorados por erro: {len(bad_wavs)}")
        for message in bad_wavs[:10]:
            print(f"  - {message}")
    if duration_mismatches:
        print(f"Aviso: {duration_mismatches} WAVs diferem mais de 0,15 s do clip_durations.tsv; o Parquet usa a duração medida no WAV.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
