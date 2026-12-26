"""Reproducible portfolio case studies; all records are synthetic, not employer data."""
from pathlib import Path
import json, sqlite3, html
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"; OUT=ROOT/"outputs"
def save(df,name):
    df.to_csv(OUT/f"{name}.csv",index=False)

def make_churn():
    rng=np.random.default_rng(622)
    n=2400
    tenure=rng.integers(1,73,n); tickets=rng.poisson(1.5,n); contract=rng.choice(["Monthly","Annual","Two-year"],n,p=[.5,.32,.18]); spend=rng.uniform(400,2800,n).round(2)
    late=rng.binomial(3,.18,n)
    logits=-1.7+.22*tickets+.45*late-.026*tenure+.85*(contract=="Monthly")+.00018*(spend-1500)
    prob=1/(1+np.exp(-logits))
    return pd.DataFrame({"customer_id":np.arange(1,n+1),"tenure_months":tenure,"support_tickets":tickets,"contract":contract,"monthly_charge":spend,"late_payments":late,"churn":rng.binomial(1,prob)})

def churn_analysis(df):
    assert df.customer_id.is_unique and df.churn.isin([0,1]).all()
    groups=df.groupby("contract",as_index=False).agg(customers=("customer_id","size"),churned=("churn","sum"))
    groups["churn_rate_pct"]=(100*groups.churned/groups.customers).round(2)
    save(groups,"churn_contract")
    by_ticket=df.assign(ticket_band=pd.cut(df.support_tickets,[-1,0,2,99],labels=["0","1-2","3+"])).groupby("ticket_band",observed=True,as_index=False).agg(customers=("customer_id","size"),churned=("churn","sum"))
    by_ticket["churn_rate_pct"]=(100*by_ticket.churned/by_ticket.customers).round(2);save(by_ticket,"churn_tickets")
    x=df.drop(columns=["customer_id","churn"]);y=df.churn
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.25,random_state=42,stratify=y)
    pre=ColumnTransformer([("numeric",StandardScaler(),["tenure_months","support_tickets","monthly_charge","late_payments"]),("contract",OneHotEncoder(handle_unknown="ignore"),["contract"])])
    model=make_pipeline(pre,LogisticRegression(max_iter=2000));model.fit(x_train,y_train)
    scores=model.predict_proba(x_test)[:,1]
    metrics={"customers":len(df),"churned":int(y.sum()),"churn_pct":round(100*y.mean(),2),"test_roc_auc":round(roc_auc_score(y_test,scores),3),"test_size":len(y_test)}
    rep=classification_report(y_test,model.predict(x_test),output_dict=True,zero_division=0)
    (OUT/"churn_model_metrics.json").write_text(json.dumps(rep,indent=2))
    return metrics,groups,by_ticket

def chart(df,x,y,title,filename,kind="bar"):
    fig,ax=plt.subplots(figsize=(9,4.4));fig.patch.set_facecolor("#f7fafc");ax.set_facecolor("#f7fafc")
    if kind=="line":ax.plot(df[x].astype(str),df[y],marker="o",color="#137f82",linewidth=2.4)
    else:ax.bar(df[x].astype(str),df[y],color="#137f82",width=.55)
    ax.set_title(title,loc="left",weight="bold",pad=12);ax.spines[["top","right","left"]].set_visible(False);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    ax.tick_params(axis="x",rotation=25 if len(df)>7 else 0);fig.tight_layout();fig.savefig(OUT/filename,dpi=150);plt.close(fig)

def main():
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    raw=make_churn()
    raw.to_csv(DATA/'churn.csv',index=False)
    metrics,contracts,tickets=churn_analysis(raw)
    chart(contracts,"contract","churn_rate_pct","Churn rate by contract (%)","churn_contract.png")
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))

if __name__=="__main__":main()
