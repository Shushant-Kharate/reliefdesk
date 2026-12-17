# ReliefDesk – offline AI triage for disaster help messages

**Live demo:** https://shushant-kharate.github.io/reliefdesk/?demo=1 (loads a synthetic flood chat)
**App:** https://shushant-kharate.github.io/reliefdesk/

When a flood hits, volunteer control rooms get hundreds of WhatsApp and SMS help messages in English, Hindi, Hinglish and Malayalam. People read them by hand, copy them into spreadsheets, miss the urgent ones, and send help to the same family three times because the plea was forwarded three times. Mobile data is often down at exactly that moment.

ReliefDesk turns that pile into a **ranked, de-duplicated, explained queue**, entirely in the browser, with **no server, no account, no API key and no internet needed**.

![Priority queue on desktop](docs/desktop.png)

## What it does

| | |
|---|---|
| **Ingest** | Paste messages, or load a WhatsApp chat export (`.txt`, Android and iOS formats) or a CSV. |
| **On-device AI** | A multinomial Naive Bayes classifier (unigrams + bigrams) is trained in the browser at start-up on a labelled seed set, and sorts each message into one of 7 needs: rescue, medical, food, water, shelter, missing person, info/offer. Hinglish, Devanagari and Manglish words are mapped to shared features (`paani` = `pani` = `पानी` = water). |
| **Explained urgency** | A 0–100 score from cues a coordinator can check: people trapped, on a roof, water rising, unconscious, bleeding, pregnant, children, elderly, dialysis/oxygen, no food for days, and so on. Offers of help and "we are safe now" messages are pushed down. Every case shows its reasons. |
| **Extraction** | Phone numbers (tap to call), people count ("8 log", "family of five"), location hints (PIN code, "near …", GPS, map links). |
| **Duplicate merge** | Forwards of the same plea (same phone number or cosine similarity ≥ 0.72) become one case with a report count. |
| **Human in charge** | Change any label and the model retrains on this device with that correction. Assign cases to yourself, add notes, mark resolved. Low-confidence results are flagged "unsure, please check". |
| **Works offline** | PWA with a cache-first service worker; data stays in `localStorage` on the device. |
| **Sync without internet** | Export a case file (`.json`) and send it to another volunteer by Bluetooth, USB or any app. Import merges by case id, newest update wins. CSV export for the official control room (formula-injection safe). |

<img src="docs/mobile.jpg" alt="ReliefDesk on a phone" width="280">

## How the judging criteria are met

- **Innovation:** reads the WhatsApp traffic control rooms already get, in Indian code-mixed languages, and explains every score; no install on the victim's side.
- **Technical feasibility:** working app, 13 automated tests, no build step, no paid service.
- **Scalability:** any phone or laptop with a browser; each volunteer device is independent; file sync scales across teams; languages are added through the seed set and synonym table.
- **Problem fit & impact:** built around the lessons of Chennai 2015, Kerala 2018 and Wayanad 2024, where triage of forwarded messages was manual.
- **Resilience:** no network, no server, no key. If the model is unsure, it says so, and the rules still rank the case.

## Accuracy (honest numbers)

On a held-out set of 30 messages written separately from the training seed (`test/holdout.mjs`), the classifier labels **29/30 (96.7 %)** correctly. This is a small, self-written test set, so treat it as a smoke test, not a benchmark. Real messages are messier; that is why every label can be corrected and the app learns from corrections.

## Run it

No install needed: open the live link. To run locally:

```bash
cd reliefdesk
python -m http.server 8000      # then open http://localhost:8000/?demo=1
node --test test/triage.test.mjs # 13 tests, Node 18+
```

## Files

- `src/triage.js`: tokenizer, Naive Bayes, urgency cues, extraction, duplicate merge, WhatsApp parser, case-file merge, CSV (pure functions)
- `src/seed.js`: labelled seed messages (all written for this project, synthetic)
- `app.js`, `index.html`, `styles.css`: UI
- `sw.js`, `manifest.webmanifest`: offline PWA
- `sample/demo-chat.txt`: synthetic demo chat (all names, places and numbers are made up)
- `test/`: tests and held-out set

## Limits

- **Not an emergency service.** It is a volunteer aid next to official channels (112, 1070, 1077, NDRF/SDMA). It does not verify that a request is real.
- Urgency is a heuristic ranking, not medical triage. A person decides.
- The model is small and seed-trained; Malayalam is covered only in Latin letters, and other languages are not yet covered.
- Location hints are text, not geocoding.
- File sync is not real-time: two volunteers can act on the same case between syncs.
- Exported files contain names and phone numbers: share only within the relief team.

## Related work

Kerala Rescue (2018), the Chennai Rains volunteer sheet (2015), Ushahidi, Sahana Eden, QCRI's AIDR and CrisisNLP datasets, and Nongor (an offline Bangladesh flood SOS app, the closest prior work). ReliefDesk differs by taking in existing WhatsApp/SMS forwards in Indian code-mixed languages, in a browser, with no install, server or model download. Details: see the project's research notes.

## Credits & licence

Built by Shushant Kharate (solo) for AI Vibeathon 1.0, with AI-assisted development. No third-party code or libraries. MIT licence.
