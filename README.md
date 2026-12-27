# Deep Learning for Computer Vision end-term prep

A dark, client-side study site for the IITM BS Deep Learning for Computer Vision (DA5006) end term. It is for someone who has not studied and has little time.

**Open it:** https://manyakaistha.github.io/computer-vision-endterm/

- **Lessons**, ordered by marks in recent end terms, with the newest papers counting most. Each one teaches the prerequisites first, then works through real questions. Topics are labelled Must know, Should know or If time allows.
- **Practice**, using only real past-paper questions. Take a 50-mark mock mixed like the May 2025 to May 2026 end terms, drill one topic, sit a whole paper, or redo what you got wrong.
- **Past papers**, to search and filter by topic, paper and type.
- **Calculators**, to check CNN sizes, filters, receptive fields, IoU, attention, RNN counts, optimisers, VAEs, DDPM and InfoNCE by hand.
- **Ask AI**, which opens your question and its solution as a prompt in the AI chat you use.

Progress stays in your browser. There is no account or server.

## Where the questions come from

`data/bank.json` holds 483 questions from 20 papers: 282 questions from 8 end terms (ranging from 19 to 100 marks) and 201 quiz questions from 12 quizzes that help with end-term topics. Answers are the official answer keys. The worked solutions are AI-written. Each was first solved without the key, then compared with it.

Some official keys look wrong, contradict another paper, or depend on a convention the question leaves out. `data/flags.json` lists 81 notes covering 40 flagged questions in the bank (19 end term, 21 quiz). The site explains the problem next to the question. Where another answer can be defended, the site accepts both (30 questions: 14 end term, 16 quiz) and keeps the question out of mocks and drills.

Some source quiz PDFs had gaps: three quiz questions were cut off at the ends of their PDFs (the last questions of September 2024 Quiz 1, September 2024 Quiz 2, and September 2025 Quiz 2), and near-identical quizzes (such as January 2026 Quiz 1, September 2024 Quiz 1, and September 2024 Quiz 2) are left out of the bank.

The May 2026 morning end-term paper (100 marks, 37 questions) is kept out of lessons, mocks and drills until you attempt it, so you can use it as a final test.

## Work on it

```sh
npm ci
npm run build            # writes _site/
npm test                 # marking and mock-paper rules
npm run check            # links, anchors, images and maths in the built site
npm run e2e              # drives installed Google Chrome through the whole site
```

| Path | What it is |
| :-- | :-- |
| `content/` | Home page, formula sheet and lessons, in Markdown |
| `data/` | Question bank, topic labels, routing and answer-key notes |
| `site-assets/` | Browser code, styles and question figures |
| `scripts/` | Build and checks. The `.py` scripts made the bank from the original PDFs, which are not in this repository |

Pushing to `main` publishes the site.
