# Code and data for "Small service facilities as hidden linkers: how urban streets cluster and mix functions"

<p align="center">
  <img src="docs/overview.png" alt="The 51 cities, a street read as a chain of sites, the three shuffles and how seams between functions are measured" width="100%">
</p>

*Streets read as chains of sites (Fig. 1 of the paper): the 51 cities; how the places along a street become a
chain; the three shuffles that the observed order is compared with; and how seams between functions are measured.*

This folder holds the analysis pipeline of the paper, a small sample of the input data, the aggregated results
of the 51 study cities, and tests. It is self-contained: nothing outside this folder is needed.

| Path | Content |
|---|---|
| `code/` | the pipeline, one script per step (`s00_…` to `s26_…`), and three shared modules (`seqlib.py`, `regions.py`, `cities.py`) |
| `run_pipeline.py` | runs the steps in order, stage by stage |
| `data/input/city_v2/` | input data of three small cities (Kigali, Kochi and Cambridge, UK) for the tests |
| `data/input/overture_categories.csv` | the Overture taxonomy of place categories (levels 1 and 2) |
| `results_51cities/` | aggregated results of the 51 cities: the source data of the figures and tables |
| `tests/` | unit tests on synthetic streets and a test of the pipeline on the three sample cities |
| `docs/` | the figure shown above |

## 1. Install

Python 3.10 or later. The tests pass with Python 3.11 (numpy 1.26, pandas 2.1, networkx 3.2) and with Python 3.13
(numpy 2.5, pandas 3.0, networkx 3.7).

```
pip install -r requirements.txt
```

## 2. Quick checks (about three minutes in all)

Run every command from this folder.

```
python -m pytest tests -q
```

runs 18 tests in about one minute (section 6).

```
python run_pipeline.py kigali kochi_japan cambridge_uk --quick --stages core variants sides units maps checks
```

runs the pipeline on the three sample cities with few shuffles, in about two minutes (the variants of streets and
buffers on two of them), and writes to
`data/output/revision/`. Three small cities are enough to check that every step runs; they are not enough
to reproduce the results of the paper, which rest on 51 cities.

```
python code/s24_figures.py --base results_51cities
python code/s23_si_tables.py --base results_51cities
python code/s25_story_numbers.py --base results_51cities
```

redraw the figures of the paper (`results_51cities/figures/`, PDF and PNG), rebuild the tables of the
Supplementary Information (`results_51cities/si_tables/`, Markdown) and recompute the numbers quoted in the
text (`results_51cities/story_numbers.md`, each with its source file) from the aggregated results of the
51 cities, in under a minute. The map panels (Fig. 1b, Fig. 2g, Supplementary Figs. 9 and 10) are drawn from
the chains and street segments of single cities, which are too large for this repository; they are left out
with a note unless the full data are present (section 3). As shipped, `results_51cities/figures/` holds the figures
as they appear in the paper, map panels included; the first command overwrites them (`--out <folder>` writes
elsewhere).

## 3. Full reproduction

1. **Data.** `python code/s00_download_data.py --release 2026-09-23.1` downloads the places and road segments
   of the 51 cities from that release of Overture Maps (about 4 GB; needs `pip install overturemaps`).
2. **Pipeline.** `python run_pipeline.py` runs the stages `core variants sides units maps checks tables figures`
   on every city in `data/input/city_v2/`. On a desktop computer the 51 cities take several hours.
   Steps skip cities whose output exists, so an interrupted run can simply be started again.
3. **Two stages are not run by default**: `--stages osm` (OpenStreetMap places of six cities from the ohsome
   API, snapshot of 27 July 2026; needs internet) and `--stages topics` (LDA topics of the original analysis;
   needs `gensim`).
4. `python code/s22_ghsl_population.py` reads the population of each city from the GHSL Urban Centre Database
   (R2024A), which has to be downloaded to `data/input/ghsl/` first.

Every step draws its random numbers from a seed fixed in the script (and the name of the city), so a run
with the same arguments gives the same numbers.

## 4. Steps

| Script | What it does | In the paper |
|---|---|---|
| `s00_download_data.py` | downloads places and road segments from one release of Overture Maps and clips the roads to the study area | Methods 4.2 |
| `s01_build_chains.py` | builds the chains: each place is assigned to the nearest segment whose buffer contains it and ordered by its projected position; also the variants of streets, buffers and assignment | Methods 4.3; Table 1; Supp. Section S2 |
| `s02_original_analyses.py` | the analyses of the original submission re-examined against shuffled streets: segment lengths, recurring patterns and their fits, diversity by chain length | Supp. Section S10; Supp. Figs. 1, 8; Supp. Table 34 |
| `s03_topics.py` | LDA topics of the original analysis: coherence and stability across seeds | Supp. Section S10 |
| `s04_sequence.py` | sites (places within 3 m merged) and order along streets: like neighbours against N1 and N2, share of neighbour information in order, adjacency by distance, flanks of commercial runs | Fig. 3c; Supp. Fig. 3; Supp. Section S4; Supp. Tables 6, 7, 20 |
| `s05_compare_variants.py` | the measures of s04 under every variant of sites, labels, streets and buffers | Fig. 5e; Supp. Table 30 |
| `s06_junctions.py` | distance of every site to the nearest junction | used by s09 and s18 |
| `s07_local_rules.py` | how much of each street feature maximum-entropy models with local rules reproduce | Supp. Table 17 |
| `s08_regional_summary.py` | regions of the cities and a first regional comparison of s04 | used by s14 |
| `s09_street_types.py` | streets with a theme; positions at junctions and street ends by street type | Fig. 3d; Supp. Sections S5, S6; Supp. Tables 13, 21 |
| `s10_local_diversity.py` | diversity in windows of 2–10 consecutive sites against exact expectations under N2 and N1 | Supp. Fig. 3; Supp. Table 8 |
| `s11_linkers.py` | how often a site stands between two different functions (its neighbours belong to different level-1 domains), against N2 and N3; the predefined groups of categories | Fig. 3a, b; Fig. 4a–c, e; Supp. Fig. 5; Supp. Tables 18, 19 |
| `s12_beyond_pairs.py` | order beyond neighbouring pairs for the six letters: runs, alternation and hand-over, single inserts, J2, against N3 (its measures by pair of letters are tabulated in s13) | Fig. 2c; Supp. Table 12 |
| `s13_pair_rules.py` | every pair of functions split into sharing a street (E2/E1) and standing next door (O/E2); rules across cities; alternation, hand-over and single inserts by pair of letters | Fig. 2a, b, d, f; Supp. Figs. 2, 4; Supp. Tables 10, 11, 14, 16; Supp. Data 1 |
| `s14_regions.py` | fifteen features per city and the comparison of regions | Fig. 5a; Supp. Tables 25, 26; Supp. Data 2 |
| `s15_sides.py` | chains in which the two sides of every street are separate streets | Fig. 5e; Supp. Table 31 |
| `s16_networks.py` | co-location networks of categories, raw and corrected for what each street contains; centrality of categories | Fig. 4c–e; Supp. Fig. 7; Supp. Tables 23, 24 |
| `s17_osm.py` | replication with OpenStreetMap places in six cities | Fig. 5e; Supp. Table 33 |
| `s18_street_units.py` | like neighbours across the ends of segments; streets joined from junction to junction and straight on through junctions | Fig. 5e; Supp. Tables 9, 32 |
| `s19_street_maps.py` | streets with a run of at least three like sites, observed and shuffled | Fig. 2g; Supp. Fig. 9 |
| `s20_repeat_maps.py` | streets with a sequence of 3, 6 or 10 sites that recurs on another street | Supp. Fig. 10 |
| `s21_checks.py` | positional error and alternation; split-half reliability; equal density of places; rules of mixing pooled by region; neighbour diversity | Fig. 2e; Fig. 4a; Fig. 5b–d; Supp. Fig. 5; Supp. Tables 15, 27–29 |
| `s22_ghsl_population.py` | population of each city from the GHSL urban centres | Table 1 |
| `s23_si_tables.py` | all tables of the Supplementary Information and Supplementary Data 1 | Supp. Tables 1–34 |
| `s24_figures.py` | all figures | Figs. 1–5; Supp. Figs. 1–10 |
| `s25_story_numbers.py` | the numbers quoted in the text that are not in a table: the predefined groups against all other sites, the sign test of each category across cities, counts and centrality against standing between functions | Results 2.2–2.4; legends of Figs. 3–5 |
| `s26_clear_seams.py` | exact test at clear seams: a site between a run of one letter and a run of another, with a letter of its own; the probability that it belongs to a category is the share of that category among the street's sites of other letters, with no shuffling | Fig. 3e; Supp. Fig. 6; Supp. Tables 18, 22 |

The three null models are in `seqlib.py`: `shuffle_city` (N1: labels shuffled across the city),
`shuffle_street` (N2: shuffled within each street) and `shuffle_doublet` (N3: a random order of each street
with the same pairs of neighbours and the same first and last site), with the exact expectations under N1 and N2.

### Names used in the code and the outputs

Some folders and columns keep working names from earlier stages of the project:

| Name in the outputs | Meaning in the paper |
|---|---|
| `sequence/` | order along streets (s04) |
| `grammar/` | pair rules: sharing a street and standing next door (s13) |
| `phrases/` | order beyond neighbouring pairs (s12) |
| `linkers/`, `joins` | sites between two different functions (s11) |
| `dialects/` | city features and regions (s14) |
| `generative/` | what local rules reproduce (s07) |
| `joints/` | ends of segments and street units (s18) |
| `R3`, `R0`, `R10` | radius within which places are merged into one site (3 m in the main analysis) |
| group `original catalysts` | the five categories most central in raw co-location networks |

## 5. Results of the 51 cities

`results_51cities/` has the layout of `data/output/revision/` and holds the aggregated tables that the figures
and the tables of the Supplementary Information are made from (about 20 MB): one folder per step, with a table per
city where a figure shows cities, `checks/` (s21), `clear_seams/` (s26), `si_tables/` (s23), `story_numbers.md`
(s25), `figures/` (s24), `cities_table1.csv` (the cities, with population from
s22) and `chains/_build_logs.csv` (places and segments kept at each step of s01). The chains themselves
(one row per place: its category, street segment and position) are too large for this repository; steps s00 and
s01 rebuild them from the pinned release of Overture Maps (section 3).

## 6. Tests

- `tests/test_seqlib.py` (10 tests, synthetic streets): places within the radius are merged into sites; N2 keeps
  what each street contains, N1 keeps how common each label is, N3 keeps every pair of neighbours, the composition
  and the two ends of each street; the exact expectations under N1 and N2 agree with simulation; the expected
  numbers of pairs sum to the number of neighbouring pairs; ln(O/E1) = ln(E2/E1) + ln(O/E2).
- `tests/test_synthetic_city.py`: the order analysis (s04) is run on two synthetic cities. Where like sites were
  placed in runs, it finds them next door far more often than the street's composition implies; where the same
  streets were shuffled, it finds no order effect; in both it finds that like sites share streets.
- `tests/test_pipeline_sample.py` (4 tests): runs the core stage and the checks on the three sample cities and
  compares the numbers of places, sites and neighbouring pairs and the exact expectations with stored values.
  `tests/make_expected.py` writes these values.
- `tests/test_clear_seams.py` (3 tests, synthetic streets): a clear seam needs a run of one letter on each side
  and a site of a third letter between them; the expected number is the share of the category among the street's
  sites of other letters; sites placed at random between runs show no excess.

## 7. Data sources and licences

- Places and road segments: Overture Maps, release 2026-09-23.1 (places: CDLA-Permissive-2.0; transportation:
  ODbL, derived from OpenStreetMap). The sample data in `data/input/city_v2/` are unmodified extracts of that
  release for the study areas of three cities.
- OpenStreetMap places (s17): © OpenStreetMap contributors, ODbL, through the ohsome API.
- Population (s22): GHSL Urban Centre Database R2024A, European Commission, Joint Research Centre.
- Land outline of Fig. 1a (`data/input/basemap/`): Natural Earth, public domain.
- Code: GPL-3.0 (see `LICENSE` in the root of the repository).
