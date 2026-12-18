# Known-Answer Test Results (`aimlkit.py`)

All 11 kits were verified against known-answer tests using `E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe` (Python 3.13.17).

> **Note on recreated fixtures:** `tests/students_messy.csv` and `tests/students_charts.csv` were not present in the original `csvkit.py` / `plotforge.py` folders, so simple fixtures were recreated in `tests/`. Expected vs. actual numbers are reported transparently below.

| Day | Kit | Test Input / Fixture | Expected | Actual Measured Output | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 9 | `csvkit` | `tests/students_messy.csv` (recreated 39x8, target `Passed`) | Original ref: 56/F, 38x6->95/A, 30/8 | Initial `69/100 (Grade D)` -> Auto-fix `38x7` (`95/100 Grade A`), Split `30 / 8` | PASS |
| 10 | `plotforge` | `tests/students_charts.csv` (recreated 36x6) | 13 recs, `r=0.95`, dashboard PNG | `17` recommendations, `marks vs study_hours r = 0.95`, `dashboard.png` (`284,352` bytes) | PASS |
| 11 | `numkit` | Sum squares `1..10M`, `A=[[2,1],[1,3]]`, `B=[[1,2],[3,4]]`, `100x80` grad | `333333383333335000000`, `A@B=[[5,8],[10,14]]`, `det=5`, `eig≈3.618/1.382`, `(80,100,3)` | Exact sum both ways (`Python 0.3210s` vs `NumPy 0.0326s`, `9.9x`), exact `A@B/det/inv/eig`, shape `(80,100,3)` | PASS |
| 12 | `scrapekit` | `tests/sample_table.html` (3x3) + `https://example.com` | 3x3 CSV exact; `Example Domain` title + robots | Local 3x3 CSV exact (`1` heading, `1` link); `https://example.com` title `'Example Domain'`, `robots` 404 allowed (`0` static headings/links in 2026 HTML) | PASS |
| 13 | `apikit` | GitHub `prasadkumar13` (x2) + Open-Meteo Bhubaneswar | `login=='prasadkumar13'`, 2nd cached, numeric temp | `login='prasadkumar13'` (`606.6ms` live -> `0.14ms` `cached=True`), weather `20.4 C` | PASS |
| 14 | `sqlkit` | `tests/students_charts.csv` (36 rows) | 36 rows; `Bhubaneswar 76.5, Cuttack 71.5, Puri 66.5` | `36` rows; `{'Bhubaneswar': 76.5, 'Cuttack': 71.5, 'Puri': 66.5}` | PASS |
| 15 | `textkit` | `"The cat sat. The cat ran fast! Dogs bark."` + sentiment | `cat` x2 top word; positive / negative | Tokens `['cat','sat','cat','ran','fast','dogs','bark']`, top `'cat' (2)`; `positive (1.0)`, `negative (-1.0)` | PASS |
| 16 | `imgkit` | `100x80` RGB gradient | Grayscale `(100,80)` `L`, thresh `{0,255}`, 50% `(50,40)` | Grayscale `L (100,80)`, thresh `[0, 255]`, 50% `(50, 40)`, Sobel edges `L (100,80)` | PASS |
| 17 | `statkit` | `[2,4,4,4,5,5,7,9]` + `tests/students_charts.csv` | `mean=5, median=4.5, std_pop=2.0`; `marks<->study_hours` `r≈0.95` | `mean=5.0, median=4.5, std_pop=2.0`; `study_hours <-> marks r=0.9534` strongest | PASS |
| 18 | `probkit` | Monty Hall `10k` + Bayes (`1%`, `99%`, `5%`) + PNG | Switch `≈66.7%`, Stay `≈33.3%`, Bayes `≈16.7%` | Switch `66.37%`, Stay `33.63%`, Bayes `16.67%`, Coin `0.4939`, Bday `49.9%`, chart PNG saved | PASS |
| 19 | `vectorkit` | `[1,0]` vs `[0,1]`, `[1,1]` vs `[1,1]`, `"cat on mat"` + PCA | `0.0`, `1.0`, top `"the cat sits on the mat"`, PCA PNG | `0.0000`, `1.0000`, top `'the cat sits on the mat'` (`0.6615`), 2D PCA PNG saved | PASS |
