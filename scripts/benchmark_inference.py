"""Benchmark frozen classifiers in isolated GPU processes without changing checkpoints."""
import argparse,csv,hashlib,json,os,random,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MODELS=("resnet50","mobilenetv2","efficientnetb0")

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def save_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")

def worker(a):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE","1")
    import time
    import numpy as np
    import tensorflow as tf
    from PIL import Image
    sys.path.insert(0,str(ROOT/"src"))
    import palmgrade.models
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus=tf.config.list_physical_devices("GPU")
    if not gpus: raise RuntimeError("A TensorFlow GPU is required")
    for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
    tf.config.experimental.enable_tensor_float_32_execution(True)
    tf.keras.mixed_precision.set_global_policy("float32")
    tf.keras.utils.set_random_seed(42)
    with (ROOT/"manifests/split_v1.csv").open(encoding="utf-8",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["split"]=="validation"]
    rows=sorted(rows,key=lambda r:hashlib.sha256(r["path"].encode()).hexdigest())[:16]
    images=[]
    for r in rows:
        with Image.open(ROOT/"Dataset/Images"/r["path"]) as im:
            images.append(np.asarray(im.convert("RGB").resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32))
    checkpoint=ROOT/"runs"/a.worker/"best.h5"
    before=sha(checkpoint)
    with tf.device("/GPU:0"):
        model=tf.keras.models.load_model(str(checkpoint),compile=False)
        x=tf.constant(np.stack(images),dtype=tf.float32)
        output=model(x[:1],training=False)
    if "GPU" not in output.device.upper(): raise RuntimeError("Inference did not run on GPU")
    info={"model":a.worker,"round":a.round,"checkpoint_sha256":before,
          "checkpoint_bytes":checkpoint.stat().st_size,"parameters":model.count_params(),
          "weight_tensor_bytes":sum(int(np.prod(w.shape))*w.dtype.size for w in model.weights),
          "tensorflow":tf.__version__,"gpu":tf.config.experimental.get_device_details(gpus[0]),
          "output_device":output.device,"tf32":True,"precision":"float32",
          "cudnn_autotune":os.environ.get("TF_CUDNN_USE_AUTOTUNE"),"batches":{}}
    for batch in (1,16):
        with tf.device("/GPU:0"):
            inp=tf.identity(x[:batch])
            @tf.function(input_signature=[tf.TensorSpec((batch,224,224,3),tf.float32)],autograph=False,jit_compile=False)
            def infer(t): return model(t,training=False)
            for _ in range(a.warmup): infer(inp).numpy()
            timings=[]
            for _ in range(a.iterations):
                start=time.perf_counter_ns()
                result=infer(inp).numpy()
                timings.append((time.perf_counter_ns()-start)/1e6)
            if not np.isfinite(result).all(): raise RuntimeError("Nonfinite output")
        info["batches"][str(batch)]={"latency_ms":timings}
    if a.round==0:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"inference.h5"
            model.save(str(path),include_optimizer=False,save_format="h5")
            restored=tf.keras.models.load_model(str(path),compile=False)
            ref=model(x[:1],training=False).numpy()
            got=restored(x[:1],training=False).numpy()
            error=float(np.max(np.abs(ref-got)))
            if error>1e-5: raise RuntimeError(f"Reload parity failed {error}")
            info["inference_h5_bytes"]=path.stat().st_size
            info["reload_max_abs_error"]=error
            del restored
    if sha(checkpoint)!=before: raise RuntimeError("Checkpoint changed")
    save_json(a.out/f"{a.worker}_round{a.round}.json",info)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"results/inference_study_v1")
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--warmup",type=int,default=50)
    p.add_argument("--iterations",type=int,default=100)
    p.add_argument("--worker",choices=MODELS)
    p.add_argument("--round",type=int,default=0)
    a=p.parse_args()
    a.out=a.out.resolve()
    if a.worker: worker(a);return
    if a.out.exists() and any(a.out.iterdir()): raise FileExistsError("Use a new output directory")
    a.out.mkdir(parents=True,exist_ok=True)
    import numpy as np
    hardware=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],text=True).strip()
    order=[]
    for n in range(a.rounds):
        names=list(MODELS);random.Random(42+n).shuffle(names)
        for name in names:
            order.append(name)
            print(f"Round {n+1}: {name}",flush=True)
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",name,"--round",str(n),
                            "--out",str(a.out),"--warmup",str(a.warmup),"--iterations",str(a.iterations)],check=True)
    summary={"hardware":hardware,"rounds":a.rounds,"warmup_per_batch":a.warmup,"iterations_per_round":a.iterations,
             "order":order,"timing":"GPU-resident inputs, tf.function float32, TF32 enabled, output.numpy() synchronisation included; decode excluded",
             "models":{}}
    for name in MODELS:
        runs=[json.loads((a.out/f"{name}_round{i}.json").read_text(encoding="utf-8")) for i in range(a.rounds)]
        first=runs[0]
        result={k:first[k] for k in ("checkpoint_sha256","checkpoint_bytes","parameters","weight_tensor_bytes",
                                      "inference_h5_bytes","reload_max_abs_error","tensorflow","gpu")}
        result["batches"]={}
        for batch in ("1","16"):
            t=np.array([v for run in runs for v in run["batches"][batch]["latency_ms"]])
            result["batches"][batch]={"n":len(t),"mean_ms":float(t.mean()),"median_ms":float(np.median(t)),
                "p95_ms":float(np.percentile(t,95)),"std_ms":float(t.std()),
                "images_per_second_at_mean":float(int(batch)*1000/t.mean()),
                "round_mean_ms":[float(np.mean(run["batches"][batch]["latency_ms"])) for run in runs]}
        summary["models"][name]=result
    save_json(a.out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__": main()
