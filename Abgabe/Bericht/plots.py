import numpy as np, csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
B="C:/Users/ginal/Downloads/NeuralNetworks/"; OUT=B+"Bericht/figures/"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":0.3,"savefig.bbox":"tight"})
CM, CF = "#1f5fa8", "#c4572a"
R={}
for r in csv.DictReader(open(B+"Ergebnisse.csv",encoding="utf-8-sig")):
    R[(r["dataset"],float(r["learning_rate"]),int(r["hidden_nodes"]),int(r["epochs"]))]=float(r["performance"])
def de(v): return f"{v:.4f}".replace(".",",")
def series(ax,ds,xs,keyf,color,title,xlabel):
    ys=[R[(ds,)+keyf(x)] for x in xs]
    pos=range(len(xs))
    ax.plot(pos,ys,"o-",color=color,lw=2,ms=7)
    for p,y in zip(pos,ys): ax.annotate(de(y),(p,y),textcoords="offset points",xytext=(0,8),ha="center",fontsize=9)
    ax.set_xticks(list(pos)); ax.set_xticklabels([str(x).replace(".",",") for x in xs])
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Performance (Testdaten)")
    lo,hi=min(ys),max(ys); pad=(hi-lo)*0.35+0.005; ax.set_ylim(lo-pad,hi+pad)
    ax.set_xlim(-0.4,len(xs)-0.6)
for name,xs,kf,xl in [("lr",[0.1,0.3,0.6],lambda x:(x,100,1),"Lernrate"),
                      ("hidden",[25,100,250],lambda x:(0.3,x,1),"Hidden-Knoten"),
                      ("epochs",[1,3,5],lambda x:(0.3,100,x),"Epochen")]:
    fig,axs=plt.subplots(1,2,figsize=(8,3.1))
    series(axs[0],"mnist",xs,kf,CM,"MNIST",xl); series(axs[1],"fashion",xs,kf,CF,"Fashion-MNIST",xl)
    fig.tight_layout(); fig.savefig(OUT+f"perf_{name}.pdf"); plt.close(fig)
def loss(path):
    rows=list(csv.DictReader(open(path))); return np.array([int(r["images"]) for r in rows]),np.array([float(r["loss"]) for r in rows])
# 5d: loss curves for 1,3,5 epochs
for ds,folder,suffix,color in [("mnist","MNIST","mnist_train",CM),("fashion","Fashion","mnist_fashion_train",CF)]:
    fig,axs=plt.subplots(1,3,figsize=(10,3),sharey=True)
    for ax,ep in zip(axs,[1,3,5]):
        x,y=loss(f"{B}{folder}/loss_784-100-10_lr0.3_ep{ep}_{suffix}.csv")
        ax.plot(x/60000,y,color=color,lw=1.2)
        for e in range(1,ep): ax.axvline(e,color="grey",ls=":",lw=1)
        ax.set_title(f"{ep} Epoche{'n' if ep>1 else ''}"); ax.set_xlabel("Trainingsfortschritt [Epochen]")
        ax.set_xlim(0,ep)
    axs[0].set_ylabel("Loss (Mittel je 1000 Bilder)")
    fig.tight_layout(); fig.savefig(OUT+f"loss_epochs_{ds}.pdf"); plt.close(fig)
# loss vs learning rate, both datasets
fig,axs=plt.subplots(1,2,figsize=(8,3),sharey=True)
for ax,(title,folder,suffix) in zip(axs,[("MNIST","MNIST","mnist_train"),("Fashion-MNIST","Fashion","mnist_fashion_train")]):
    for lr,c in [(0.1,"#2a9d8f"),(0.3,"#555555"),(0.6,"#c1121f")]:
        x,y=loss(f"{B}{folder}/loss_784-100-10_lr{lr}_ep1_{suffix}.csv")
        ax.plot(x,y,color=c,lw=1.3,label=f"lr {str(lr).replace('.',',')}")
    ax.set_title(title); ax.set_xlabel("trainierte Bilder"); ax.legend(frameon=False)
axs[0].set_ylabel("Loss (Mittel je 1000 Bilder)")
fig.tight_layout(); fig.savefig(OUT+"loss_lr.pdf"); plt.close(fig)
# confusion matrix fashion lr0.1
def loadw(p):
    with open(p) as f:
        i,h,o=map(int,f.readline().split(','))
        wih=np.array([list(map(float,f.readline().split(','))) for _ in range(i)])
        who=np.array([list(map(float,f.readline().split(','))) for _ in range(h)])
    return wih,who
d=np.loadtxt(B+"Fashion/mnist_fashion_test.csv",delimiter=','); y=d[:,0].astype(int); x=d[:,1:]*0.99/255+0.01
wih,who=loadw(B+"Fashion/weights_784-100-10_lr0.1_ep1_mnist_fashion_train.txt")
s=lambda z:1/(1+np.exp(-z)); p=(s(s(x@wih)@who)).argmax(1)
cm=np.zeros((10,10),int)
for a,b in zip(y,p): cm[a,b]+=1
labels=["T-Shirt/Top","Hose","Pullover","Kleid","Mantel","Sandale","Hemd","Sneaker","Tasche","Stiefelette"]
fig,ax=plt.subplots(figsize=(6.4,5.4)); ax.grid(False)
im=ax.imshow(cm,cmap="Blues")
for i in range(10):
    for j in range(10):
        if cm[i,j]>0: ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=7,color="white" if cm[i,j]>500 else "black")
ax.set_xticks(range(10)); ax.set_xticklabels(labels,rotation=45,ha="right"); ax.set_yticks(range(10)); ax.set_yticklabels(labels)
ax.set_xlabel("vom Netz erkannt"); ax.set_ylabel("tatsächliche Klasse")
fig.tight_layout(); fig.savefig(OUT+"confusion_fashion_lr0.1.pdf"); plt.close(fig)
print("ok")
