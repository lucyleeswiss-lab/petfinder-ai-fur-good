# Competition constraints and rubric (verified)

Verified on 2026-12-16 12:15 KST from the live competition pages while signed in as the entrant
account (`lucyleego`), right after accepting the rules. Competition id 179593, Research
Hackathon, no leaderboard, no entry fee.

## Timeline

| item | value |
|---|---|
| start | 2026-12-15 |
| final submission deadline | 2027-02-28 23:59 UTC (2027-03-01 08:59 KST) |
| winners announced | 2027-04-30 (anticipated) |
| after close | Writeups and attached notebooks become public; the Writeup is licensed CC BY 4.0 |

## Required deliverables

1. **Media Gallery** — cover image, product screenshots, YouTube walkthrough ≤ 3 minutes.
2. **Public Kaggle Notebook** — reproducible analysis/model, attached under *Project Files*, runs
   end to end.
3. **Public Project Link** — the live system (site, app, or integrable component) kept online
   through judging, plus a public GitHub repository for code that lives outside the notebook.
   Gated or judge-only access is allowed to protect paid API usage.
4. **Writeup** — ≤ 1,500 words: who pays and how the money reaches PetFinder.my, shelters or
   rescuers; which payment/sponsor hooks are simulated; how the model was validated; estimated
   monthly hosting + inference cost per 1,000 active users versus expected funds raised.
5. Judge-only credentials, if any, go in a separate **private** notebook shared with the judges —
   never in the Writeup or an attached notebook.

## Eligibility and constraints

- The system must be testable by judges on fresh inputs, purely digital (no physical
  merchandise, warehousing or delivery), and **must not scrape or send automated requests to the
  live PetFinder.my site or app**; historical PetFinder datasets hosted on Kaggle are allowed.
- Data science/ML must be a real part of the product; a website with no analysis or model is not
  eligible.
- Teams up to 5; **one submission per team** (one Writeup), editable until the deadline.
- External data and models are allowed under a reasonableness standard (equally accessible to all
  participants at no cost); AutoML is allowed.
- Residents of Crimea, DNR/LNR, Cuba, Iran and North Korea are excluded; the entrant is in Korea.
- Competition data is for non-commercial competition/academic use only and may not be
  redistributed to non-participants.
- A winning entry must be licensed under an OSI license (e.g. Apache 2.0 or MIT for code,
  CC BY 4.0 for documentation), delivered with reproduction documentation including training and
  inference code, and the winner must sign prize-acceptance documents including a **W-8BEN**
  within two weeks of notification and reply to the notification within one week.

## Rubric (100 points, each category scored 0–4 then scaled)

| category | weight | what judges look for |
|---|---|---|
| Data Science & Modeling | 30 | ML solves a real part of the product; sound validation, sensible baselines, honest error analysis in the notebook |
| Impact & Viability | 30 | the system can raise meaningful funds; realistic reasons for users/owners/sponsors to pay; safeguards against bots and abuse |
| Functionality & UX | 20 | reliable on new inputs, intuitive, clean connection to the notebook model, handles edge cases |
| Operating Cost & Margin | 10 | cost per 1,000 users versus expected funds raised; classical models, caching and client-side inference score higher than expensive API chains |
| Writeup & Demo Video | 10 | clear problem, method, costs, validation and limitations; straightforward ≤3-minute video |

Scale: 4 excellent (strong quantitative validation, reliable live system, realistic cost numbers),
3 good, 2 average (thin validation or revenue/cost gaps), 1 poor, 0 fail.
Screening: demo videos first, top 100 shortlisted, then full scoring.

## Prizes

- Main Track: $20,000 / $10,000 / $5,000.
- Category awards, $5,000 each and stackable with the Main Track:
  - **Budget Deployment** — highest-scoring system with near-zero inference and hosting cost
    (classical ML, browser ONNX/WebGPU, static hosting).
  - **Community Engagement** — data-backed system turning verified community engagement into
    funding, including bot/abuse filtering.
  - **Premium Feature** — a tool pet owners willingly pay a few dollars to use.

## Judges

Andy Koh (Founder & CEO, PetFinder.my) · Martyna Plomecka (Research Scientist, Google DeepMind) ·
Kelvin Cheah (GM, SPCA Selangor) · TP Lim (Jane Goodall's Roots & Shoots Malaysia) ·
Benjamin Minixhofer (PetFinder.my AI Task Force) · Mongrel Jedi (PetFinder.my).
