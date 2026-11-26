"""
Run the analysis pipeline of the paper, stage by stage.

    python run_pipeline.py                         all stages that need no internet, every city with input data
    python run_pipeline.py --quick kigali kochi_japan cambridge_uk
                                                   the three sample cities with fewer shuffles (a few minutes)
    python run_pipeline.py --stages core sides     chosen stages only

Run from this folder (the folder that holds run_pipeline.py). Every script can also be run on its own; the
commands are printed as they run.

Stages
  core      chains (s01), the original analyses re-examined (s02), order along streets (s04), junctions (s06),
            what local rules reproduce (s07), regional summary (s08), street themes (s09), local diversity (s10),
            sites between two functions (s11), runs and seams beyond pairs (s12), pair rules (s13), city features
            and regions (s14), networks (s16)
  variants  site radius 0, 1 and 10 m, generic labels removed, confidence of at least 0.5, and the eleven
            specifications of streets and buffers (s01, s04), with the comparison table (s05)
  sides     the two sides of each street analysed as separate streets (s15, then s04, s09-s14)
  units     streets joined from junction to junction and straight on through junctions (s18, then s04, s10-s13)
  maps      street maps of runs and of recurring sequences (s19, s20)
  checks    positional noise, split-half reliability, equal density, regional pooling, neighbour diversity (s21);
            exact test at clear seams (s26)
  tables    the tables of the Supplementary Information (s23) and the numbers
            quoted in the text (s25)                                               needs the 51 cities
  figures   all figures (s24)                                                      needs the 51 cities
  topics    LDA topics of the original analysis (s03; needs gensim; slow)          not run by default
  osm       OpenStreetMap replication in six cities (s17; needs internet)          not run by default

Inputs : data/input/city_v2/<city>/   (three sample cities are included; s00_download_data.py fetches the rest)
Outputs: data/output/revision/
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "code")
PY = sys.executable
OUT = os.path.join("data", "output", "revision")
INPUT = os.path.join("data", "input", "city_v2")

SENSITIVITY = ["buf_x0.5", "buf_x0.75", "buf_x1.25", "buf_uniform25", "buf_uniform50", "with_motorway_trunk",
               "with_service", "no_stack_filter", "conf_0.5", "conf_0.7", "assign_all"]
SENS_CITIES = ["london", "new_york", "tokyo", "paris", "sao_paulo", "mexico_city", "bangalore", "cairo", "lagos",
               "nairobi", "kyoto", "amsterdam"]
MAP_CITIES = ["cairo", "london", "new_york", "sao_paulo", "tokyo"]
DEFAULT = ["core", "variants", "sides", "units", "maps", "checks", "tables", "figures"]
ALL = DEFAULT + ["topics", "osm"]


def run(script, *args):
    cmd = [PY, os.path.join(CODE, script + ".py")] + [str(a) for a in args]
    print("\n>>> python code/" + script + ".py " + " ".join(str(a) for a in args), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=HERE)
    print(f"<<< {time.time() - t0:.0f} s", flush=True)


def o(*parts):
    return os.path.join(OUT, *parts)


def main():
    ap = argparse.ArgumentParser(description="Run the analysis pipeline stage by stage.")
    ap.add_argument("cities", nargs="*", help="cities to process (default: every city with input data)")
    ap.add_argument("--stages", nargs="+", default=DEFAULT, choices=ALL)
    ap.add_argument("--quick", action="store_true", help="fewer shuffles and permutations (for a test run)")
    ap.add_argument("--sens-cities", nargs="*", default=None,
                    help="cities for the variants of streets and buffers (default: the 12 cities of the paper)")
    a = ap.parse_args()
    have = sorted(d for d in os.listdir(os.path.join(HERE, INPUT))
                  if os.path.exists(os.path.join(HERE, INPUT, d, f"{d}_place.geoparquet"))) \
        if os.path.isdir(os.path.join(HERE, INPUT)) else []
    cities = a.cities or have
    if not cities:
        sys.exit(f"No city data in {INPUT}. Run code/s00_download_data.py first.")
    sens = [c for c in (a.sens_cities if a.sens_cities is not None else SENS_CITIES) if c in cities]
    if not sens and a.quick and a.sens_cities is None:
        sens = cities[:2]                                   # test run: the first two cities stand in
    print(f"{len(cities)} cities: {', '.join(cities)}", flush=True)
    q = a.quick
    few = ["--reps", 20, "--reps-nc", 2, "--reps-n3", 2]                       # shuffles of the variant runs
    seq = ["--reps", 10, "--reps-nc", 2, "--reps-n3", 2] if q else []

    def downstream(chains, tag, seq_args, street_types=False, aggregate=False, regions=False):
        """Order, local diversity, sites between functions, beyond pairs and pair rules for another set of chains."""
        base = ["--chains", chains]
        run("s04_sequence", "--all", *base, "--out", o("sequence" + tag), *seq_args)
        if aggregate:
            run("s04_sequence", "--aggregate", *base, "--out", o("sequence" + tag))
        if street_types:
            run("s09_street_types", "--all", *base, "--input", os.path.join("data", "none"), "--out", o("street_types" + tag))
            run("s09_street_types", "--aggregate", "--out", o("street_types" + tag))
        for s, name in (("s10_local_diversity", "local_diversity"), ("s11_linkers", "linkers"), ("s12_beyond_pairs", "phrases")):
            run(s, "--all", *base, "--out", o(name + tag))
            if aggregate:
                run(s, "--aggregate", "--out", o(name + tag))
        extra = ["--phrases", o("phrases" + tag)] + (["--themes", o("street_types" + tag)] if street_types else [])
        run("s13_pair_rules", "--all", *base, "--out", o("grammar" + tag), "--phrases", o("phrases" + tag))
        if aggregate:
            run("s13_pair_rules", "--aggregate", "--out", o("grammar" + tag), *extra)
        if regions:
            run("s14_regions", "--seq", o("sequence" + tag, "main", "R3", "_summary_all.csv"), "--local", o("local_diversity" + tag, "R3"),
                "--themes", o("street_types" + tag, "R3"), "--linkers", o("linkers" + tag, "R3"), "--phrases", o("phrases" + tag, "R3"),
                "--grammar", o("grammar" + tag, "R3"), "--out", o("dialects" + tag), *(["--reps", 500] if q else []))

    if "core" in a.stages:
        run("s01_build_chains", "--input", INPUT, "--out", o("chains"), "--config", "main", *cities)
        run("s02_original_analyses", "--config", "main", *(["--reps", 10, "--reps-network", 3, "--boot", 10] if q else []), *cities)
        run("s04_sequence", *cities, *seq)
        run("s04_sequence", "--aggregate")
        run("s06_junctions", *cities)
        run("s06_junctions", "--aggregate")
        run("s07_local_rules", *cities, *(["--rounds", 5, "--samples", 1] if q else []))
        run("s07_local_rules", "--aggregate")
        run("s08_regional_summary")
        for s in ("s09_street_types", "s10_local_diversity", "s11_linkers", "s12_beyond_pairs", "s13_pair_rules"):
            run(s, *cities)
            run(s, "--aggregate")
        run("s14_regions", *(["--reps", 500] if q else []))
        run("s16_networks", *cities)
        run("s16_networks", "--aggregate")

    if "variants" in a.stages:
        for extra in (["--R", 1], ["--R", 10], ["--R", 0], ["--drop", "generic_leaf"], ["--drop", "l2_is_l1"], ["--min-conf", 0.5]):
            run("s04_sequence", *cities, *extra, *few)
        if sens:
            run("s01_build_chains", "--input", INPUT, "--out", o("chains"), "--config", "all_sensitivity", *sens)
            for cfg in SENSITIVITY:
                run("s04_sequence", *sens, "--config", cfg, *few)
        run("s05_compare_variants")

    if "sides" in a.stages:
        run("s15_sides", *cities)
        downstream(o("chains_sides"), "_sides", ["--reps", 10, "--reps-nc", 2, "--reps-n3", 2], street_types=True,
                   aggregate=True, regions=True)

    if "units" in a.stages:
        run("s18_street_units", *cities, "--joints", "--build")
        run("s18_street_units", "--aggregate")
        for u in ("j2j", "stroke"):
            run("s04_sequence", "--all", "--config", "sites_" + u, "--R", 0, *seq)
            for s, name in (("s10_local_diversity", "local_diversity"), ("s11_linkers", "linkers"), ("s12_beyond_pairs", "phrases")):
                run(s, "--all", "--config", "sites_" + u, "--R", 0, "--out", o(name + "_" + u))
            run("s13_pair_rules", "--all", "--config", "sites_" + u, "--R", 0, "--out", o("grammar_" + u),
                "--phrases", o("phrases_" + u))
        run("s18_street_units", "--compare")
        run("s05_compare_variants")

    if "maps" in a.stages:
        mc = [c for c in MAP_CITIES if c in cities] or cities[:3]
        run("s19_street_maps", *mc)
        run("s20_repeat_maps", *mc)

    if "topics" in a.stages:
        run("s03_topics", "--config", "main", "--k-range", "4,5" if q else "4,5,6,7,8", "--seeds", "1,2" if q else "1,2,3,4,5", *cities)

    if "osm" in a.stages:
        run("s17_osm", "--download", "--all")
        run("s17_osm", "--build", "--all")
        downstream(o("chains_osm"), "_osm", [])
        run("s17_osm", "--grid", "--all")
        run("s17_osm", "--compare")

    if "checks" in a.stages:
        run("s21_checks", *(["--quick"] if q else []))
        run("s26_clear_seams")

    if "tables" in a.stages:
        run("s23_si_tables")
        run("s25_story_numbers")

    if "figures" in a.stages:
        run("s24_figures")
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
