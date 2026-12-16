"""    python scripts/render/test_merge_gate.py

scan_missing_videos / expected_video_features / scan_missing_problems -- the MERGE GATE.

If this is wrong in one direction a holed dataset merges; in the other, a complete run never
merges. Both have happened on this pipeline.
"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import completion  # noqa: E402

fails=[]
def check(n,got,want):
    if got==want: print(f"  PASS  {n}")
    else: print(f"  FAIL  {n}\n        got : {got}\n        want: {want}"); fails.append(n)

FEATS=["observation.images.camera:front_camera","observation.depth.camera:front_camera"]

def mkproblem(root, prob, split, total, feats=FEATS, drop=(), drop_feature=None, declare=True):
    d=root/prob/split
    (d/"meta").mkdir(parents=True)
    info={"total_episodes":total}
    if declare:
        info["features"]={f:{"dtype":"video"} for f in feats}
        info["features"]["observation.state"]={"dtype":"float32"}   # non-video, must be ignored
    (d/"meta"/"info.json").write_text(json.dumps(info))
    for f in feats:
        if f==drop_feature: continue
        for e in range(total):
            if (f,e) in drop or e in drop: continue
            p=d/"videos"/f/f"chunk-{e//1000:03d}"
            p.mkdir(parents=True, exist_ok=True)
            (p/f"file-{e%1000:03d}.mp4").write_text("x")
    return d

def items(*probs): return [{"problems":list(probs)}]

print("1. a complete dataset must NOT be blocked")
with tempfile.TemporaryDirectory() as td:
    r=Path(td); mkproblem(r,"problem_000","blocks_success",5)
    check("no missing videos", completion.scan_missing_videos(str(r), items("problem_000")), [])
    check("no missing problems", completion.scan_missing_problems(str(r), items("problem_000")), [])

print("2. corrupt-source shape: declared total == recorded count (the reorient case)")
with tempfile.TemporaryDirectory() as td:
    r=Path(td)
    # source had 30 episodes, 6 unreadable -> recorder declares 24 and wrote 24 videos
    mkproblem(r,"problem_000","blocks_success",24)
    check("passes the gate (this is why the merge is not blocked)",
          completion.scan_missing_videos(str(r), items("problem_000")), [])

print("3. a real hole IS caught")
with tempfile.TemporaryDirectory() as td:
    r=Path(td); mkproblem(r,"problem_000","blocks_success",5, drop={2})
    got=completion.scan_missing_videos(str(r), items("problem_000"))
    check("episode 2 reported", [(g["problem"],g["split"],g["episode"]) for g in got],
          [("problem_000","blocks_success",2)])
    check("reported ONCE though 2 features lack it", len(got), 1)

print("4. a declared feature whose directory never appeared = every episode missing")
with tempfile.TemporaryDirectory() as td:
    r=Path(td); mkproblem(r,"problem_000","blocks_success",4, drop_feature=FEATS[1])
    got=completion.scan_missing_videos(str(r), items("problem_000"))
    check("all 4 episodes missing", sorted(g["episode"] for g in got), [0,1,2,3])

print("5. chunk math: episode 1000 lives at chunk-001/file-000.mp4")
with tempfile.TemporaryDirectory() as td:
    r=Path(td); mkproblem(r,"problem_000","blocks_success",1001, drop={1000})
    got=completion.scan_missing_videos(str(r), items("problem_000"))
    check("only episode 1000 missing", [g["episode"] for g in got], [1000])
with tempfile.TemporaryDirectory() as td:
    r=Path(td); mkproblem(r,"problem_000","blocks_success",1001)
    check("complete across the chunk boundary", completion.scan_missing_videos(str(r), items("problem_000")), [])

print("6. a problem that produced NOTHING is invisible to the video scan, caught by the other")
with tempfile.TemporaryDirectory() as td:
    r=Path(td); mkproblem(r,"problem_000","blocks_success",3)
    it=items("problem_000","problem_ghost")
    check("video scan silent about the ghost", completion.scan_missing_videos(str(r), it), [])
    check("problem scan names it", completion.scan_missing_problems(str(r), it), ["problem_ghost"])

print("7. expected_video_features ignores non-video features, falls back to disk")
with tempfile.TemporaryDirectory() as td:
    r=Path(td); d=mkproblem(r,"problem_000","blocks_success",2)
    info=json.loads((d/"meta"/"info.json").read_text())
    check("declared video features only", completion.expected_video_features(info, str(d/"videos")), sorted(FEATS))
    check("no declaration -> list disk", sorted(completion.expected_video_features({}, str(d/"videos"))), sorted(FEATS))

print()
print("ALL PASS" if not fails else f"{len(fails)} FAILURE(S): {fails}")
sys.exit(1 if fails else 0)
