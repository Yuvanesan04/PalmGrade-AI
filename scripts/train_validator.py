"""MobileNetV2 binary validator. Train and select using train/validation only."""
import argparse, csv, json, os, random, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE","0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
import numpy as np
import tensorflow as tf

def read_rows():
    with (ROOT/"manifests/validator_v2.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    seen={}
    for r in rows:
        for key in ("group_id","sha256"):
            token=(key,r[key])
            if token in seen and seen[token]!=r["split"]:
                raise ValueError(f"Cross-split {key}")
            seen[token]=r["split"]
    return rows

def dataset(rows,split,batch,seed):
    selected=[r for r in rows if r["split"]==split]
    paths=[str(ROOT/r["path"]) for r in selected]
    labels=[float(r["label"]) for r in selected]
    ds=tf.data.Dataset.from_tensor_slices((paths,labels))
    options=tf.data.Options()
    options.threading.private_threadpool_size=4
    options.threading.max_intra_op_parallelism=1
    ds=ds.with_options(options)
    if split=="train": ds=ds.shuffle(len(paths),seed=seed,reshuffle_each_iteration=True)
    def decode(path,label):
        im=tf.io.decode_jpeg(tf.io.read_file(path),channels=3)
        im=tf.image.resize(tf.cast(im,tf.float32),(224,224),antialias=True)
        im=tf.clip_by_value(im,0.,255.)
        if split=="train":
            im=tf.image.random_flip_left_right(im,seed=seed)
            im=tf.image.random_brightness(im,18.,seed=seed+1)
            im=tf.image.random_contrast(im,0.85,1.15,seed=seed+2)
            im=tf.clip_by_value(im,0.,255.)
        return im, label
    return ds.map(decode,num_parallel_calls=4).batch(batch).prefetch(2)

def build():
    inp=tf.keras.Input((224,224,3),name="rgb")
    x=tf.keras.layers.Rescaling(1./127.5,offset=-1.,name="scale")(inp)
    base=tf.keras.applications.MobileNetV2(include_top=False,weights="imagenet",input_shape=(224,224,3))
    base.trainable=False
    x=base(x,training=False)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dropout(.25)(x)
    out=tf.keras.layers.Dense(1,activation="sigmoid",name="valid_probability")(x)
    return tf.keras.Model(inp,out),base

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"runs/validator_v1")
    p.add_argument("--head-epochs",type=int,default=5)
    p.add_argument("--fine-epochs",type=int,default=12)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--allow-cpu",action="store_true")
    a=p.parse_args()
    gpus=tf.config.list_physical_devices("GPU")
    if not gpus and not a.allow_cpu: raise RuntimeError("GPU required; use --allow-cpu explicitly for CPU runs")
    for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
    tf.keras.utils.set_random_seed(a.seed)
    rows=read_rows()
    train=dataset(rows,"train",a.batch,a.seed)
    val=dataset(rows,"validation",a.batch,a.seed)
    counts=[sum(r["split"]=="train" and int(r["label"])==i for r in rows) for i in (0,1)]
    weights={i:sum(counts)/(2*counts[i]) for i in (0,1)}
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"best.h5").exists(): raise FileExistsError("Use a new output directory")
    model,base=build()
    histories=[]; losses={}; start=time.time()
    for stage,epochs,lr in [("head",a.head_epochs,1e-3),("fine",a.fine_epochs,1e-5)]:
        if stage=="fine":
            base.trainable=True
            for layer in base.layers:
                layer.trainable=not isinstance(layer,tf.keras.layers.BatchNormalization) and base.layers.index(layer)>=len(base.layers)-35
        model.compile(optimizer=tf.keras.optimizers.Adam(lr),loss="binary_crossentropy",
                      metrics=["accuracy",tf.keras.metrics.AUC(name="auc")])
        path=a.out/(stage+".h5")
        callbacks=[tf.keras.callbacks.ModelCheckpoint(str(path),monitor="val_loss",save_best_only=True),
                   tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=4,restore_best_weights=True),
                   tf.keras.callbacks.TerminateOnNaN()]
        h=model.fit(train,validation_data=val,epochs=epochs,class_weight=weights,callbacks=callbacks,verbose=2)
        for i in range(len(h.history["loss"])):
            histories.append({"stage":stage,"epoch":i+1,**{k:float(v[i]) for k,v in h.history.items()}})
        losses[stage]=min(h.history["val_loss"])
    chosen=min(losses,key=losses.get)
    model=tf.keras.models.load_model(str(a.out/(chosen+".h5")),compile=False)
    model.save(str(a.out/"best.h5"),include_optimizer=False)
    with (a.out/"history.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(histories[0]));w.writeheader();w.writerows(histories)
    info={"selected_stage":chosen,"validation_loss":losses,"seed":a.seed,"batch":a.batch,
          "head_epochs":a.head_epochs,"fine_epochs":a.fine_epochs,"class_weights":weights,
          "tensorflow":tf.__version__,"gpu":[tf.config.experimental.get_device_details(g).get("device_name",g.name) for g in gpus],
          "seconds":time.time()-start,"checkpoint_selection":"minimum unweighted validation loss"}
    (a.out/"training.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
if __name__=="__main__": main()
