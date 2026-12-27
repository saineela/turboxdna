# Draft heads and lookup, measured offline on our int4 target

Measured 2026-12-26 on this laptop's CPU; the NPU was not used. Target: Llama 3.2 1B Instruct with our `rtn_v1` int4
weights. **Tokens per pass are measured** (replay on real answers). **Every tok/s figure is a prediction**: tokens per
pass divided by assumed pass and head times. No head has run together with the NPU.

## Conclusions

1. **80 tok/s on code edit is reachable if a 7-guess pass takes about 40 ms or less.** Lookup when 3 or more tokens
   match, else three EAGLE-3 guesses continued by lookup, yields **3.94 tokens per pass** on our 5 `edit` prompts
   (3.33 to 4.83) and 4.28 on 20 other edit prompts. The pass may take 43 ms. Lookup alone allows 28 ms.
2. **It may not need a new hidden-state drain.** A linear map from the final hidden state, which the engine already
   sends to the host, gives 3.66 on `edit` and 3.80 on the other 20. The pass may then take 40 ms.
3. **One drain is almost as good as three.** From the state entering layer 13 alone: 3.90 on `edit`, 2.51 on `chat`.
4. **Chat does not reach 80 at today's pass time.** Best useful value: 2.59 tokens per pass, which needs a 23 ms pass;
   a plain pass alone takes 29.7 ms. Expect about 50 to 65 tok/s. More guesses give 3.05, but cost more time than they save.
5. EAGLE-3 beats DSpark on chat (2.59 against 2.04 with 3 guesses). With 7 guesses and lookup they tie on edit.
6. Rounding the heads to int4 costs almost nothing (edit 3.91 instead of 3.94, chat 2.54 instead of 2.59).

## Is the emulation right?

| Check | Result |
|---|---|
| Our int4 rounding against the engine's packed file (`.npk`): LM head, all output and down projections | 598,212,608 weights, 0 differ. The other matrices use the same function but were not compared |
| Best token against the engine's saved plain-greedy tokens (same preceding tokens) | chat 636/640, edit 1689/1696, repeat 591/591 = 99.6 % |
| The 11 misses | near ties: engine margin median 0.043, largest 0.238 |
| Same check with full-precision weights | 544/640 and 1558/1696, so the check does detect wrong weights |
| DSpark, full-precision target, 8 guesses, HumanEval (16 prompts) | **4.61** tokens/pass, published 4.57; by position 86 70 57 46 36 29 22 16 %, published 84 68 56 46 37 28 22 16 |
| DSpark, same, writing prompts (16) | 2.52, published 2.64 |
| EAGLE-3, full-precision target, 3 guesses, MT-Bench questions (16) | 2.73 as a chain, published 2.76 with a tree |
| Same heads on the int4 target | DSpark HumanEval 4.21, writing 2.78; EAGLE-3 3.21 (3.37 full precision) and 2.80 |

So int4 weights cost the heads 5 to 9 % on code and nothing visible on chat. Published prompts are the same files, but
we ran 16 of them, cut at 384 tokens, with our chat template. DSpark was also tried with the states one layer earlier
and later (2,8,14 kept 2.49 guesses on average, 1,7,13 kept 2.21, 3,9,15 kept 1.97), which confirms the layer numbers.

Not emulated: the cores' int16 rounding of activations, and rounding differences between 1-row and K-row programs.

## Tokens per pass, reference prompts

The brackets are the 90 % range when the prompts are redrawn. Speeds are for 1.0 / 2.0 / 3.7 ms per extra row on top of
a 29.7 ms plain pass, with pass sizes 0, 1, 3 and 7 built. Tokens per pass include the target's own token.

tok/s for 1.0/2.0/3.7 ms per guess row; plain pass 29.7 ms, DSpark 9.0 ms a run, EAGLE-3 0.5 + 3.0 ms a step

| method | K | chat: tokens/pass (90 % range), tok/s | edit: tokens/pass (90 % range), tok/s | repeat: tokens/pass (90 % range), tok/s |
|---|---|---|---|---|
| no guesses | 0 | 1.00 (1.00-1.00), 34/34/34 | 1.00 (1.00-1.00), 34/34/34 | 1.00 (1.00-1.00), 34/34/34 |
| lookup, today's rule (2+ match) | 1 | 1.04 (1.02-1.07), 35/35/35 | 1.48 (1.34-1.63), 49/48/46 | 1.98 (1.97-1.98), 65/63/59 |
| lookup, longest match 1+ | 1 | 1.08 (1.05-1.11), 36/35/35 | 1.56 (1.42-1.70), 51/50/48 | 1.99 (1.98-1.99), 65/63/60 |
| lookup + recycled successors | 1 | 1.07 (1.05-1.10), 36/35/35 | 1.55 (1.41-1.69), 51/49/47 | 1.98 (1.97-1.98), 65/63/59 |
| dspark | 1 | 1.57 (1.53-1.61), 40/39/37 | 1.81 (1.77-1.86), 46/45/43 | 1.95 (1.94-1.97), 49/48/46 |
| lookup 3+, else dspark | 1 | 1.56 (1.52-1.61), 40/39/37 | 1.81 (1.75-1.88), 53/51/49 | 1.99 (1.98-1.99), 64/62/59 |
| dspark referees lookup | 1 | 1.57 (1.53-1.61), 40/39/37 | 1.83 (1.78-1.88), 51/49/47 | 1.99 (1.98-1.99), 63/62/58 |
| eagle3 | 1 | 1.72 (1.67-1.78), 50/49/47 | 1.83 (1.81-1.87), 54/52/50 | 1.97 (1.95-1.99), 58/56/53 |
| lookup 3+, else eagle3 | 1 | 1.71 (1.67-1.75), 50/49/47 | 1.82 (1.76-1.89), 57/55/52 | 1.99 (1.98-1.99), 65/63/59 |
| eagle3 referees lookup | 1 | 1.72 (1.67-1.78), 50/49/47 | 1.84 (1.80-1.90), 56/55/52 | 1.99 (1.98-1.99), 64/62/59 |
| lookup, today's rule (2+ match) | 3 | 1.05 (1.03-1.09), 35/35/34 | 1.92 (1.59-2.36), 62/59/55 | 3.83 (3.81-3.84), 118/108/95 |
| lookup, longest match 1+ | 3 | 1.11 (1.08-1.17), 36/35/33 | 2.07 (1.74-2.52), 65/60/54 | 3.96 (3.95-3.97), 121/111/97 |
| lookup + recycled successors | 3 | 1.10 (1.06-1.14), 36/35/33 | 2.04 (1.71-2.48), 64/60/55 | 3.83 (3.81-3.84), 118/108/95 |
| dspark | 3 | 2.04 (1.90-2.20), 49/46/41 | 2.82 (2.69-2.96), 68/63/57 | 3.55 (3.42-3.67), 85/80/71 |
| lookup 3+, else dspark | 3 | 2.03 (1.88-2.19), 49/46/41 | 2.94 (2.66-3.28), 79/73/65 | 3.93 (3.89-3.97), 119/109/96 |
| dspark referees lookup | 3 | 2.03 (1.90-2.18), 49/45/41 | 2.98 (2.72-3.27), 77/72/64 | 3.93 (3.89-3.97), 118/108/95 |
| eagle3 | 3 | 2.59 (2.45-2.82), 62/58/52 | 3.06 (2.94-3.19), 73/68/61 | 3.78 (3.69-3.89), 90/84/76 |
| lookup 3+, else eagle3 | 3 | 2.56 (2.44-2.74), 61/57/51 | 3.03 (2.79-3.34), 81/75/67 | 3.96 (3.95-3.97), 120/110/96 |
| eagle3 referees lookup | 3 | 2.58 (2.44-2.77), 62/58/52 | 3.07 (2.86-3.37), 81/75/67 | 3.96 (3.95-3.97), 120/110/96 |
| lookup, today's rule (2+ match) | 7 | 1.06 (1.03-1.10), 35/34/33 | 2.26 (1.77-3.05), 70/64/57 | 7.33 (7.22-7.42), 203/172/137 |
| lookup, longest match 1+ | 7 | 1.12 (1.08-1.18), 35/32/29 | 2.48 (1.95-3.35), 71/62/51 | 7.81 (7.71-7.91), 214/180/142 |
| lookup + recycled successors | 7 | 1.11 (1.06-1.16), 35/32/29 | 2.44 (1.91-3.26), 71/63/53 | 7.33 (7.22-7.42), 203/172/137 |
| dspark | 7 | 2.16 (1.98-2.37), 47/41/34 | 3.34 (3.07-3.63), 73/64/52 | 4.69 (4.19-5.38), 103/90/73 |
| lookup 3+, else dspark | 7 | 2.15 (1.97-2.35), 47/41/34 | 3.99 (3.34-4.93), 95/81/66 | 7.51 (7.35-7.68), 203/172/137 |
| dspark referees lookup | 7 | 2.14 (1.96-2.35), 47/41/33 | 4.01 (3.32-4.93), 92/79/64 | 7.51 (7.35-7.68), 201/171/136 |
| lookup 3+, else dspark 3 guesses | 7 | 2.04 (1.88-2.20), 49/46/41 | 3.70 (3.03-4.67), 93/84/71 | 7.42 (7.29-7.54), 202/172/137 |
| lookup 3+, else dspark 3 guesses continued by lookup | 7 | 2.04 (1.88-2.20), 49/46/41 | 3.75 (3.10-4.67), 94/84/71 | 7.71 (7.45-7.91), 208/176/139 |
| eagle3 | 7 | 3.05 (2.79-3.67), 53/47/40 | 3.85 (3.49-4.26), 66/59/50 | 5.69 (5.51-5.89), 98/88/75 |
| lookup 3+, else eagle3 | 7 | 3.00 (2.75-3.55), 52/47/40 | 4.26 (3.71-5.21), 87/76/63 | 7.61 (7.51-7.73), 201/171/136 |
| eagle3 referees lookup | 7 | 3.02 (2.75-3.65), 53/47/40 | 4.31 (3.71-5.26), 87/76/63 | 7.61 (7.51-7.73), 198/168/134 |
| lookup 3+, else eagle3 3 guesses | 7 | 2.58 (2.44-2.76), 61/57/51 | 3.82 (3.23-4.68), 96/86/73 | 7.51 (7.42-7.61), 204/173/138 |
| lookup 3+, else eagle3 3 guesses continued by lookup | 7 | 2.59 (2.46-2.77), 62/58/52 | 3.94 (3.33-4.83), 98/87/74 | 7.81 (7.71-7.91), 210/177/140 |
| adaptive dspark, sizes 0/1/3/7 | 0-7 | 1.81 (1.69-1.95), 47/43/39 | 3.66 (3.02-4.62), 93/82/68 | 7.42 (7.29-7.54), 199/169/136 |
| adaptive dspark, sizes 0/1/3 | 0-3 | 1.80 (1.69-1.92), 47/43/39 | 2.86 (2.58-3.20), 77/70/62 | 3.93 (3.89-3.97), 118/108/95 |
| adaptive eagle3, sizes 0/1/3/7 | 0-7 | 2.48 (2.32-2.76), 59/56/51 | 3.96 (3.27-4.91), 95/86/74 | 7.51 (7.42-7.61), 199/170/135 |
| adaptive eagle3, sizes 0/1/3 | 0-3 | 2.44 (2.29-2.68), 62/58/53 | 3.04 (2.81-3.37), 82/76/68 | 3.96 (3.95-3.97), 120/110/96 |
| lookup 3+, else dspark, two-branch tree | 3 | 2.10 | 2.98 | 3.93 |
| lookup 3+, else dspark, two-branch tree | 7 | 2.39 | 4.14 | 7.51 |
| lookup 3+, else eagle3, two-branch tree | 3 | 2.56 | 3.01 | 3.96 |
| lookup 3+, else eagle3, two-branch tree | 7 | 3.19 | 4.35 | 7.61 |

What the names mean: "recycled successors" is Token Recycling as a chain; "referees" means the head's first guess
decides whether a match of 2 to 7 tokens is followed; "continued by lookup" means that after the head's 3 guesses, copying goes
on if at least 4 tokens (guesses included) match; "adaptive" picks 0, 1, 3 or 7 guesses from the head's own certainty.

## More prompts

68 answers written by the emulated int4 target: 20 standard library functions with a change request (`edit2`), and 16
each from MT-Bench (`chat2`), a math set and HumanEval. Some answers repeat themselves (13 of 68 have over 20 % repeated
8-token runs), which helps lookup, as it would in real use.

tok/s for 1.0/2.0/3.7 ms per guess row; plain pass 29.7 ms, DSpark 9.0 ms a run, EAGLE-3 0.5 + 3.0 ms a step

| method | K | chat2: tokens/pass (90 % range), tok/s | math: tokens/pass (90 % range), tok/s | edit2: tokens/pass (90 % range), tok/s | humaneval: tokens/pass (90 % range), tok/s |
|---|---|---|---|---|---|
| no guesses | 0 | 1.00 (1.00-1.00), 34/34/34 | 1.00 (1.00-1.00), 34/34/34 | 1.00 (1.00-1.00), 34/34/34 | 1.00 (1.00-1.00), 34/34/34 |
| lookup, today's rule (2+ match) | 1 | 1.17 (1.12-1.22), 39/38/38 | 1.27 (1.19-1.35), 42/42/41 | 1.51 (1.44-1.59), 50/49/47 | 1.26 (1.23-1.30), 42/41/40 |
| lookup, longest match 1+ | 1 | 1.25 (1.19-1.32), 41/40/39 | 1.37 (1.30-1.44), 45/44/42 | 1.57 (1.50-1.65), 51/50/48 | 1.33 (1.30-1.37), 44/43/41 |
| lookup + recycled successors | 1 | 1.24 (1.18-1.31), 41/40/39 | 1.35 (1.28-1.43), 45/44/42 | 1.56 (1.49-1.64), 51/50/48 | 1.32 (1.29-1.36), 44/43/41 |
| dspark | 1 | 1.71 (1.65-1.78), 43/42/40 | 1.88 (1.86-1.90), 47/46/44 | 1.83 (1.82-1.85), 46/45/43 | 1.86 (1.84-1.88), 47/46/44 |
| lookup 3+, else dspark | 1 | 1.67 (1.62-1.73), 44/43/41 | 1.82 (1.80-1.85), 50/49/47 | 1.85 (1.82-1.88), 54/53/50 | 1.80 (1.78-1.82), 49/48/46 |
| dspark referees lookup | 1 | 1.71 (1.65-1.77), 44/43/41 | 1.87 (1.86-1.89), 49/48/46 | 1.86 (1.84-1.88), 53/51/49 | 1.85 (1.83-1.86), 48/47/45 |
| eagle3 | 1 | 1.78 (1.75-1.82), 52/51/48 | 1.83 (1.81-1.86), 54/52/50 | 1.85 (1.84-1.87), 54/53/50 | 1.86 (1.85-1.88), 55/53/51 |
| lookup 3+, else eagle3 | 1 | 1.74 (1.70-1.77), 52/50/48 | 1.79 (1.75-1.82), 54/53/50 | 1.87 (1.85-1.89), 58/57/54 | 1.82 (1.80-1.84), 55/54/51 |
| eagle3 referees lookup | 1 | 1.78 (1.74-1.82), 52/51/49 | 1.83 (1.81-1.85), 55/53/50 | 1.88 (1.86-1.90), 58/56/53 | 1.86 (1.84-1.88), 55/54/51 |
| lookup, today's rule (2+ match) | 3 | 1.26 (1.18-1.36), 41/41/39 | 1.46 (1.31-1.61), 48/46/44 | 2.02 (1.84-2.26), 65/62/58 | 1.43 (1.37-1.50), 47/45/43 |
| lookup, longest match 1+ | 3 | 1.38 (1.28-1.51), 44/42/38 | 1.63 (1.47-1.79), 51/48/44 | 2.16 (1.97-2.39), 67/63/57 | 1.56 (1.49-1.63), 49/46/42 |
| lookup + recycled successors | 3 | 1.37 (1.26-1.50), 44/42/38 | 1.59 (1.43-1.75), 51/48/44 | 2.12 (1.94-2.36), 67/63/57 | 1.53 (1.46-1.60), 48/46/42 |
| dspark | 3 | 2.43 (2.22-2.68), 58/54/49 | 3.14 (3.04-3.24), 75/70/63 | 2.88 (2.81-2.94), 69/64/58 | 3.06 (2.96-3.16), 73/68/61 |
| lookup 3+, else dspark | 3 | 2.38 (2.19-2.60), 59/55/49 | 2.98 (2.88-3.08), 77/71/64 | 3.09 (2.97-3.23), 84/77/69 | 2.92 (2.83-3.01), 75/70/62 |
| dspark referees lookup | 3 | 2.39 (2.20-2.61), 58/54/48 | 3.03 (2.94-3.13), 75/70/63 | 3.11 (3.00-3.24), 82/76/68 | 2.97 (2.89-3.05), 73/68/61 |
| eagle3 | 3 | 2.80 (2.63-2.99), 66/62/56 | 3.05 (2.92-3.18), 72/68/61 | 3.11 (3.05-3.18), 74/69/62 | 3.21 (3.13-3.30), 76/71/64 |
| lookup 3+, else eagle3 | 3 | 2.70 (2.56-2.85), 67/62/56 | 2.88 (2.75-3.01), 74/68/61 | 3.21 (3.09-3.34), 87/80/71 | 3.04 (2.97-3.13), 78/72/65 |
| eagle3 referees lookup | 3 | 2.73 (2.59-2.90), 67/62/56 | 2.96 (2.84-3.07), 75/69/62 | 3.22 (3.11-3.34), 86/80/71 | 3.11 (3.05-3.17), 78/73/65 |
| lookup, today's rule (2+ match) | 7 | 1.31 (1.21-1.44), 42/40/37 | 1.56 (1.36-1.77), 49/46/42 | 2.42 (2.12-2.83), 75/69/62 | 1.52 (1.44-1.61), 48/45/41 |
| lookup, longest match 1+ | 7 | 1.45 (1.31-1.63), 43/39/33 | 1.76 (1.54-1.99), 52/46/38 | 2.62 (2.31-3.06), 76/66/55 | 1.68 (1.59-1.78), 49/44/37 |
| lookup + recycled successors | 7 | 1.41 (1.29-1.56), 42/38/33 | 1.71 (1.49-1.94), 51/46/39 | 2.56 (2.25-2.98), 75/67/56 | 1.63 (1.54-1.73), 48/43/36 |
| dspark | 7 | 2.76 (2.43-3.22), 61/53/43 | 4.25 (3.98-4.51), 93/81/66 | 3.45 (3.31-3.61), 76/66/54 | 4.12 (3.90-4.36), 90/78/64 |
| lookup 3+, else dspark | 7 | 2.75 (2.42-3.18), 62/53/43 | 4.02 (3.74-4.31), 93/80/65 | 4.28 (3.95-4.69), 102/87/71 | 4.02 (3.84-4.22), 92/80/65 |
| dspark referees lookup | 7 | 2.76 (2.43-3.19), 61/53/43 | 4.06 (3.82-4.32), 91/79/64 | 4.35 (4.02-4.75), 101/87/70 | 4.05 (3.86-4.25), 90/78/64 |
| lookup 3+, else dspark 3 guesses | 7 | 2.47 (2.25-2.74), 60/55/49 | 3.26 (3.00-3.56), 81/74/64 | 3.98 (3.65-4.41), 100/90/77 | 3.20 (3.06-3.37), 79/72/63 |
| lookup 3+, else dspark 3 guesses continued by lookup | 7 | 2.49 (2.27-2.76), 60/56/49 | 3.37 (3.11-3.65), 83/75/65 | 4.07 (3.73-4.50), 102/91/77 | 3.29 (3.16-3.46), 81/73/64 |
| eagle3 | 7 | 3.43 (3.11-3.84), 59/53/45 | 3.92 (3.67-4.17), 68/60/51 | 3.99 (3.86-4.14), 69/61/52 | 4.33 (4.14-4.52), 75/67/56 |
| lookup 3+, else eagle3 | 7 | 3.34 (3.04-3.72), 60/53/45 | 3.78 (3.50-4.09), 71/63/53 | 4.63 (4.29-5.03), 95/83/68 | 4.16 (4.00-4.34), 79/69/58 |
| eagle3 referees lookup | 7 | 3.35 (3.05-3.74), 60/53/45 | 3.85 (3.60-4.13), 72/64/54 | 4.65 (4.32-5.06), 95/83/69 | 4.24 (4.09-4.40), 80/70/59 |
| lookup 3+, else eagle3 3 guesses | 7 | 2.82 (2.64-3.03), 68/63/55 | 3.15 (2.87-3.44), 77/70/61 | 4.16 (3.82-4.60), 104/94/80 | 3.35 (3.22-3.50), 82/75/65 |
| lookup 3+, else eagle3 3 guesses continued by lookup | 7 | 2.86 (2.68-3.08), 69/63/55 | 3.25 (2.95-3.55), 79/72/62 | 4.28 (3.94-4.71), 106/95/80 | 3.45 (3.32-3.60), 84/76/66 |
| adaptive dspark, sizes 0/1/3/7 | 0-7 | 2.40 (2.13-2.78), 62/55/47 | 3.55 (3.31-3.83), 88/77/63 | 3.91 (3.57-4.32), 100/88/73 | 3.56 (3.36-3.77), 88/77/64 |
| adaptive dspark, sizes 0/1/3 | 0-3 | 2.22 (2.03-2.46), 57/53/47 | 2.98 (2.86-3.09), 75/70/61 | 2.99 (2.86-3.14), 81/74/65 | 2.89 (2.80-2.98), 73/68/60 |
| adaptive eagle3, sizes 0/1/3/7 | 0-7 | 2.86 (2.59-3.20), 67/62/55 | 3.31 (3.05-3.59), 76/70/61 | 4.18 (3.85-4.61), 101/91/78 | 3.63 (3.49-3.78), 81/74/64 |
| adaptive eagle3, sizes 0/1/3 | 0-3 | 2.61 (2.44-2.80), 67/63/56 | 2.91 (2.78-3.02), 75/70/63 | 3.15 (3.03-3.28), 86/80/71 | 3.05 (2.99-3.12), 78/73/65 |
| lookup 3+, else dspark, two-branch tree | 3 | 2.41 | 3.01 | 3.12 | 2.93 |
| lookup 3+, else dspark, two-branch tree | 7 | 2.92 | 4.04 | 4.48 | 4.16 |
| lookup 3+, else eagle3, two-branch tree | 3 | 2.72 | 2.93 | 3.21 | 3.03 |
| lookup 3+, else eagle3, two-branch tree | 7 | 3.58 | 3.92 | 4.81 | 4.34 |

## Predicted tok/s for stated pass times

Pass time = the whole verify pass including host work, without drafting. Head time is added: EAGLE-3 0.5 ms + 3 ms per
step, DSpark 9 ms.

| set | method | K | tokens/pass | head ms/pass | pass ms allowed for 80 tok/s | tok/s at a pass of 25 / 30 / 35 / 40 / 45 / 50 ms |
|---|---|---|---|---|---|---|
| chat | lookup alone (2+) | 7 | 1.06 | 0.0 | 13 | 42 / 35 / 30 / 26 / 24 / 21 |
| chat | lookup 3+, else DSpark | 7 | 2.15 | 8.8 | 18 | 63 / 55 / 49 / 44 / 40 / 36 |
| chat | lookup 3+, else EAGLE-3 | 3 | 2.56 | 9.2 | 23 | 75 / 65 / 58 / 52 / 47 / 43 |
| chat | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 2.59 | 9.3 | 23 | 76 / 66 / 59 / 53 / 48 / 44 |
| edit | lookup alone (2+) | 7 | 2.26 | 0.0 | 28 | 90 / 75 / 65 / 57 / 50 / 45 |
| edit | lookup 3+, else DSpark | 7 | 3.99 | 5.4 | 44 | 131 / 113 / 99 / 88 / 79 / 72 |
| edit | lookup 3+, else EAGLE-3 | 3 | 3.03 | 4.5 | 33 | 103 / 88 / 77 / 68 / 61 / 56 |
| edit | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 3.94 | 5.9 | 43 | 128 / 110 / 96 / 86 / 77 / 71 |
| repeat | lookup alone (2+) | 7 | 7.33 | 0.0 | 92 | 293 / 244 / 209 / 183 / 163 / 146 |
| repeat | lookup 3+, else DSpark | 7 | 7.51 | 0.6 | 93 | 294 / 246 / 211 / 185 / 165 / 149 |
| repeat | lookup 3+, else EAGLE-3 | 3 | 3.96 | 0.3 | 49 | 156 / 131 / 112 / 98 / 87 / 79 |
| repeat | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 7.81 | 0.6 | 97 | 305 / 255 / 219 / 192 / 171 / 154 |
| set | method | K | tokens/pass | head ms/pass | pass ms allowed for 80 tok/s | tok/s at a pass of 25 / 30 / 35 / 40 / 45 / 50 ms |
|---|---|---|---|---|---|---|
| chat2 | lookup alone (2+) | 7 | 1.31 | 0.0 | 16 | 52 / 44 / 37 / 33 / 29 / 26 |
| chat2 | lookup 3+, else DSpark | 7 | 2.75 | 8.1 | 26 | 83 / 72 / 64 / 57 / 52 / 47 |
| chat2 | lookup 3+, else EAGLE-3 | 3 | 2.70 | 7.7 | 26 | 83 / 72 / 63 / 57 / 51 / 47 |
| chat2 | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 2.86 | 8.1 | 28 | 86 / 75 / 66 / 59 / 54 / 49 |
| math | lookup alone (2+) | 7 | 1.56 | 0.0 | 19 | 62 / 52 / 44 / 39 / 35 / 31 |
| math | lookup 3+, else DSpark | 7 | 4.02 | 6.6 | 44 | 127 / 110 / 96 / 86 / 78 / 71 |
| math | lookup 3+, else EAGLE-3 | 3 | 2.88 | 6.5 | 30 | 92 / 79 / 69 / 62 / 56 / 51 |
| math | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 3.25 | 7.3 | 33 | 101 / 87 / 77 / 69 / 62 / 57 |
| edit2 | lookup alone (2+) | 7 | 2.42 | 0.0 | 30 | 97 / 81 / 69 / 60 / 54 / 48 |
| edit2 | lookup 3+, else DSpark | 7 | 4.28 | 5.4 | 48 | 141 / 121 / 106 / 94 / 85 / 77 |
| edit2 | lookup 3+, else EAGLE-3 | 3 | 3.21 | 4.3 | 36 | 110 / 94 / 82 / 72 / 65 / 59 |
| edit2 | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 4.28 | 5.7 | 48 | 139 / 120 / 105 / 94 / 84 / 77 |
| humaneval | lookup alone (2+) | 7 | 1.52 | 0.0 | 19 | 61 / 51 / 43 / 38 / 34 / 30 |
| humaneval | lookup 3+, else DSpark | 7 | 4.02 | 6.9 | 43 | 126 / 109 / 96 / 86 / 77 / 71 |
| humaneval | lookup 3+, else EAGLE-3 | 3 | 3.04 | 6.4 | 32 | 97 / 84 / 74 / 66 / 59 / 54 |
| humaneval | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 3.45 | 7.2 | 36 | 107 / 93 / 82 / 73 / 66 / 60 |

EAGLE-3 fed only from the state entering layer 13 (one drain):

| chat | lookup 3+, else EAGLE-3 | 3 | 2.48 | 9.1 | 22 | 73 / 63 / 56 / 50 / 46 / 42 |
| chat | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 2.51 | 9.2 | 22 | 73 / 64 / 57 / 51 / 46 / 42 |
| edit | lookup 3+, else EAGLE-3 | 3 | 3.02 | 4.6 | 33 | 102 / 87 / 76 / 68 / 61 / 55 |
| edit | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 3.90 | 5.9 | 43 | 126 / 109 / 95 / 85 / 77 / 70 |
| repeat | lookup 3+, else EAGLE-3 | 3 | 3.96 | 0.3 | 49 | 156 / 131 / 112 / 98 / 87 / 79 |
| repeat | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 7.81 | 0.6 | 97 | 305 / 255 / 219 / 192 / 171 / 154 |

EAGLE-3 fed only from the final hidden state (no new drain):

| chat | lookup 3+, else EAGLE-3 | 3 | 1.88 | 9.2 | 14 | 55 / 48 / 43 / 38 / 35 / 32 |
| chat | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 1.90 | 9.3 | 14 | 55 / 48 / 43 / 39 / 35 / 32 |
| edit | lookup 3+, else EAGLE-3 | 3 | 2.88 | 4.8 | 31 | 97 / 83 / 72 / 64 / 58 / 53 |
| edit | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 3.66 | 6.1 | 40 | 118 / 101 / 89 / 79 / 72 / 65 |
| repeat | lookup 3+, else EAGLE-3 | 3 | 3.93 | 0.3 | 49 | 155 / 130 / 111 / 98 / 87 / 78 |
| repeat | lookup 3+, else EAGLE-3 x 3 + lookup | 7 | 7.61 | 0.6 | 95 | 297 / 249 / 214 / 187 / 167 / 150 |

## Other combinations tried

- **Fewer hidden states.** Least squares maps "state + token embedding" to the head's fused input; the map replaces the
  head's own `fc` layer and is smaller. The reference prompts were never used for fitting. For the extra prompts, each half
  was predicted from the other half. Tokens per pass, EAGLE-3 x 3 + lookup, K 7:

  | Set | three states | layer 13 only | final state only |
  |---|---|---|---|
  | chat | 2.59 | 2.51 | 1.90 |
  | edit | 3.94 | 3.90 | 3.66 |
  | repeat | 7.81 | 7.81 | 7.61 |
  | chat2 | 2.86 | 2.66 | 2.19 |
  | math | 3.25 | 3.11 | 2.57 |
  | edit2 | 4.28 | 4.21 | 3.80 |
  | humaneval | 3.45 | 3.36 | 3.01 |

  Fine-tuning the head on the final state would probably recover part of the chat loss. Not tried; needs a GPU.
- **Both heads, the surer one drafts:** no better than EAGLE-3 alone (edit 4.15 against 4.26, chat 2.85 against 3.00, K 7).
  From an earlier version of `policies.py`; the rule was removed, so the commands below do not reproduce it.
- **Two-branch tree:** +0.1 to 0.2 at K 7, nothing at K 3. Not worth the mask work.
- **Token Recycling:** no gain over plain lookup (2.44 against 2.48 on edit). This was a chain, not the paper's 80-node tree.
- **Match length for lookup:** 3 is a good threshold. Values from 3 to 6 differ by at most 2 tok/s on `edit2`.
- **Adaptive draft length:** no clear gain over the fixed rule.
- **Smaller EAGLE-3 output layer:** the output layer is 67M of the 109M weights read per step. Keeping only token ids
  below 8192 plus those already in the text halves a step and loses about 2 % of the right first guesses on edit, but
  8 to 16 % on chat. Counted on first guesses only, not replayed.

## Head time on this CPU

`head_cost.py`, random weights, stock PyTorch kernels, attention left out, while other work used the machine:

| | weights read | bf16 | int8 (4 / 6 threads, best) |
|---|---|---|---|
| DSpark, one block | 326M | 34 to 37 ms | 17.4 / 21.7 ms |
| EAGLE-3, one step | 109M | 10 to 11 ms | 5.6 / 6.1 ms |

Read bandwidth was 23 to 25 GB/s, so int8 is limited by memory. The assumed 3 ms and 9 ms are **estimates** for an int4
kernel that does not exist yet. With today's int8 times, three EAGLE-3 steps take 17 to 18 ms instead of 9.5, and
`edit` at a 40 ms pass drops from 86 to about 77 tok/s.

## What it needs from the kernels

1. A verify pass with 8 rows (7 guesses), at most about 40 ms including host work. This is the decisive number and is not
   measured. A 4-row pass alone needs 33 ms on edit.
2. A second, cheaper size for 4 rows, because passes drafted by the head often have only 3 guesses.
3. The final hidden state of **every** row back on the host (today's 2-row program does this for its rows). Enough for edit.
4. For chat: one more drain, the residual state entering layer 13, 4 KB per row in bf16. Not three.
5. A causal chain is enough: no tree masks, no block masks, no Q/K norms on the NPU.
6. On the CPU: an int4 kernel for EAGLE-3 (about 60 MB per step). Its cache must also be fed on lookup passes and for the
   prompt.
7. The same rounding for 1-row and K-row passes, as `drafting.md` 2.2 explains; otherwise the text differs from plain decoding.

## Confidence

- Tokens per pass: high for the emulation and heads, medium for the average on new prompts. Prompts differ a lot:
  within `edit`, the recommended rule gives 2.99 (`comments`) to 6.08 (`validate`).
- Speeds: low until the 8-row pass and an int4 head kernel are timed.
- The no-drain result: medium. It holds on 5 + 20 edit prompts, but the map was fitted on only 31,728 positions.

## Downloads and licenses

| What | Size | License | SHA-256 of the weights |
|---|---|---|---|
| `rasyosef/Llama-3.2-1B-Instruct-DSpark` -> `models/draft-dspark` | 604 MB | Llama 3.2 Community License | `f189f2a0ae5095352aac3e470dac80aa432783b60722c1d484da7cd7e7737c6e` |
| `ViezeVingertjes/Llama-3.2-1B-Instruct-EAGLE3` -> `models/draft-eagle3` | 244 MB | Llama 3.2 Community License ("Built with Llama" if redistributed) | `d929de536bc9a8532cfcce2cf56ad65d9cbf57b938de2a3b607f1982e65e446d` |
| `RedHatAI/speculator_benchmarks`: three `.jsonl` prompt files | 0.3 MB | Apache-2.0 (HumanEval part MIT) | |

Only `.safetensors`, `.json`, `.jsonl`, README and LICENSE files; both hashes match Hugging Face's listing. No downloaded
code was run or imported.

## Commands

From the project root, with `PY=tools/mlir-aie/ironenv/Scripts/python.exe` (Git Bash). About 2.5 hours in total. The
prompt files go to `cache/draft-eval/data/` first
(`https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/resolve/main/<HumanEval|writing|math_reasoning>.jsonl`).

```
$PY -B -m ngpu.eval.verify_pack                  # int4 rounding against the engine's file
$PY -B -m ngpu.eval.verify_target                # tokens against the engine's saved answers
$PY -B -m ngpu.eval.collect ref                  # heads on the 15 reference answers
$PY -B -m ngpu.eval.collect ref --head-int4      # same, heads in int4
$PY -B -m ngpu.eval.generate                     # 68 more answers, int4 target
$PY -B -m ngpu.eval.collect int4
$PY -B -m ngpu.eval.generate --full              # 32 answers, full precision, for the published figures
$PY -B -m ngpu.eval.collect full
$PY -B -m ngpu.eval.verify_heads
$PY -B -m ngpu.eval.policies ref int4 ref-hint4  # the big tables
$PY -B -m ngpu.eval.tune                         # match-length thresholds, extra prompts only
$PY -B -m ngpu.eval.features                     # which hidden states are needed
$PY -B -m ngpu.eval.features h_final h13
$PY -B -m ngpu.eval.budget ref int4 ref-hint4 ref-from-h13 int4-from-h13 ref-from-h_final int4-from-h_final
$PY -B -m ngpu.eval.head_cost 6 4
```

RAM: `generate.py` holds about 2.4 GB of weights. An early version of `collect.py` reserved 5.7 GB for some minutes and free RAM
fell to 2.8 GB; the heads were then switched to bf16. The peak was not measured again.

`cache/draft-eval/` keeps the answers and guess tables, so `policies`, `tune` and `budget` run in under a minute. The large
weight copy and hidden states (3.4 GB) were deleted; the commands above make them again.
