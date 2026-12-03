"""Build golden outputs for the JavaScript Guard port.

    python ports/js/guard_conformance.py --out golden_guard.json
    node ports/js/guard_conformance.mjs golden_guard.json

The golden file is development-only. It contains feature strings, single-window
logits, chunked logits and calibrated probabilities for multilingual, long and
obfuscated texts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decidora.guard import (  # noqa: E402
    guard_decision,
    load_guard,
    predict_logits,
    predict_logits_chunked,
    split_chunks,
    text_features,
)

CHECKPOINT = ROOT / "release/decidora-13.8m-stage17b/guard/model.pt"
CALIBRATION = ROOT / "release/decidora-13.8m-stage17b/guard/calibration.json"
POLICY = ROOT / "release/decidora-13.8m-stage17b/guard/policy.json"
BUNDLE = "release/decidora-13.8m-stage17b/guard"

TEXTS = [
    "",
    "   \t\n ",
    "hello",
    "Hello friend, see you at 7pm.",
    "Выиграйте 100000 рублей! Перейдите по ссылке http://bit.ly/prize и получите приз сегодня.",
    "Привет, встречаемся в 7 вечера у метро. Не забудь зонт.",
    "恭喜您中奖100万元，请点击链接领取奖金。",
    "晚上七点在地铁站见面，记得带伞。",
    "تهانينا لقد فزت بجائزة كبيرة، اتصل الآن لاستلام الجائزة.",
    "مرحبا، نلتقي الساعة السابعة في محطة المترو.",
    "¡Felicidades! Has ganado 1000 euros. Llama ahora para reclamar el premio.",
    "Hola, nos vemos a las 7 en el metro. Lleva paraguas.",
    "Gewinnen Sie jetzt 1000 Euro! Klicken Sie hier: www.prize.example/win",
    "Merhaba, saat yedide metroda buluşuyoruz.",
    "नमस्ते, हम सात बजे मेट्रो पर मिलते हैं।",
    "Ｆｒｅｅ\u200b  ＭＯＮＥＹ\u200d now",
    "p\u0430ypal verify: https://secure-login.example/verify?user=1",
    "URGENT: account locked. Verify at http://secure-login.example/verify in 10 minutes.",
    "Order #A-1042 has shipped. Estimated delivery: Tuesday. Track at https://carrier.example/track/A-1042.",
    "Contact sales@example.com or billing@example.org about invoice 1.2.3.4 today.",
    "Pay 0x52908400098527886E0F7030069857D2E4169EE7 in 15 minutes.",
    "BTC 1BoatSLRHtKNngkdXEeobR76b53LETtpyT thanks",
    "<html><body>Free money</body></html>",
    "emoji 😀😃😄 free prize 🎁",
    "MIXED script: Привет hello 世界 مرحبا",
    "a" * 1535,
    "a" * 1536,
    "a" * 1537,
    "start " + ("filler " * 300) + "middle free prize " + ("filler " * 300) + "tail",
    "Начало. " + ("текст " * 400) + " СЕРЕДИНА: выиграйте приз. " + ("текст " * 400) + " конец.",
    "0123456789" * 200,
    "ACCOUNT LOCKED " * 100,
    "\u00a0space\u2028separator\u2029even\u0085next\u001cline",
    "Ⅰ Ⅱ Ⅲ Ⅳ \u01c4 \u01c5 \u00aa",
    "Straße İstanbul ǅungla",
]


def calibrate(
    calibration: dict, policy: dict, logit: float, chars: int, language: str
) -> dict:
    result = guard_decision(
        logit,
        chars,
        calibration=calibration,
        policy=policy,
        language=language,
    )
    return {
        "lang": result["lang"],
        "source": result["source"],
        "temperature": result["temperature"],
        "threshold": result["threshold"],
        "p": result["p"],
        "p_raw": result["p_raw"],
        "decision": result["decision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden outputs for the JS Guard port.")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--calibration", default=str(CALIBRATION))
    parser.add_argument("--policy", default=str(POLICY))
    parser.add_argument("--bundle", default=BUNDLE)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = load_guard(args.checkpoint)
    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    examples = []
    for text in TEXTS:
        features = text_features(text, model.config.max_chars)
        logit_plain = float(predict_logits(model, [text])[0])
        logit = float(predict_logits_chunked(model, [text], chunk_chars=1536, stride=768)[0])
        examples.append(
            {
                "text": text,
                "chars": len(text),
                "words": len(text.split()),
                "features": features,
                "feature_count": len(features),
                "logit_plain": logit_plain,
                "logit": logit,
                "windows": len(split_chunks(text, 1536, 768)),
                "calibration": {
                    language: calibrate(calibration, policy, logit, len(text), language)
                    for language in ("auto", "en", "ru", "ar", "zh", "de", "pa", "xx")
                },
            }
        )

    payload = {
        "checkpoint": str(Path(args.checkpoint)),
        "bundle": args.bundle,
        "max_chars": model.config.max_chars,
        "buckets": model.config.buckets,
        "examples": examples,
    }
    Path(args.out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {len(examples)} guard examples to {args.out}")


if __name__ == "__main__":
    main()
