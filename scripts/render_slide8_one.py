import argparse, json, os
import numpy as np
from PIL import Image
from avs.actions import ActionSpace
from avs.config import load_config
from avs.dataset import Dataset
from avs.envs import make_env

CONFIGS = {
    "exp1": {
        "data_dir": "data/exp1_glasses_contam",
        "ep_file": "results/exp1_glasses_contam_finalDC/episodes.jsonl",
        "episode_id": 4,
        "steps": [(0, "step0_init"), (1, "step_mid"), (2, "step_best")],
        "overrides": [
            "env.isaac.asym_skin_enabled=true",
            "env.isaac.enable_glasses=true",
            "perception.lens_contamination_enabled=true",
            "env.isaac.debug_save_dir=null",
        ],
    },
    "exp2": {
        "data_dir": "data/exp2_noglasses_contam",
        "ep_file": "results/exp2_noglasses_contam_finalDC/episodes.jsonl",
        "episode_id": 2,
        "steps": [(0, "step0_init"), (3, "step_mid"), (5, "step_best")],
        "overrides": [
            "env.isaac.asym_skin_enabled=true",
            "env.isaac.enable_glasses=false",
            "perception.lens_contamination_enabled=true",
            "env.isaac.debug_save_dir=null",
        ],
    },
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["exp1", "exp2"], required=True)
    parser.add_argument("--dry-run-mock", action="store_true")
    args = parser.parse_args()

    item = CONFIGS[args.exp]
    out_dir = "/tmp/test_slide8_warm_mock" if args.dry_run_mock else "results/slide8_visuals"
    os.makedirs(out_dir, exist_ok=True)

    if args.dry_run_mock:
        def apply_contam(rgb):
            return rgb
    else:
        from avs.perception import apply_lens_contamination
        def apply_contam(rgb):
            return apply_lens_contamination(rgb, enabled=True)

    with open(item["ep_file"]) as f:
        eps = [json.loads(line) for line in f if json.loads(line).get("policy") == "learned"]
    ep = next(e for e in eps if e["episode_id"] == item["episode_id"])
    ds = Dataset.load_many([item["data_dir"]])
    scene = next(s for s in ds.scenes if s["scene_id"] == ep["scene_id"])

    overrides = list(item["overrides"])
    if args.dry_run_mock:
        overrides.append("env.backend=mock")

    cfg = load_config("configs/isaac_example.yaml", overrides)
    space = ActionSpace.from_config(cfg["action_space"])
    env, _ = make_env(cfg, space)

    env.load_scene(scene)
    sample_vp = space.sample_viewpoint(np.random.default_rng(0))

    # 關鍵暖機：在正式截取 Step 0 前連續渲染 6 次，讓 USD/PBR 皮膚材質與光線追蹤完全串流完成
    st0 = ep["trace"][item["steps"][0][0]]
    vp0_kw = dict(vars(sample_vp))
    vp0_kw["azimuth"], vp0_kw["elevation"] = float(st0["az"]), float(st0["el"])
    env.move_to(type(sample_vp)(**vp0_kw))
    warmup_n = 1 if args.dry_run_mock else 6
    for _ in range(warmup_n):
        _ = env.render()

    for st_idx, role in item["steps"]:
        st = ep["trace"][st_idx]
        vp_kw = dict(vars(sample_vp))
        vp_kw["azimuth"], vp_kw["elevation"] = float(st["az"]), float(st["el"])
        env.move_to(type(sample_vp)(**vp_kw))
        # 每切換一次視角多做 1 次穩定渲染再截圖
        if not args.dry_run_mock:
            _ = env.render()
        frame = env.render()
        raw_rgb = np.asarray(frame.rgb if hasattr(frame, "rgb") else frame["rgb"], dtype=np.uint8)
        img_arr = apply_contam(raw_rgb)

        out_path = os.path.join(out_dir, f"{args.exp}_{role}_s{st_idx}.png")
        Image.fromarray(img_arr).save(out_path)
        print(f"[Saved] {out_path} | mean_brightness={img_arr.mean():.1f}")

    env.close()
    print(f"[DONE {args.exp}]")

if __name__ == "__main__":
    main()
