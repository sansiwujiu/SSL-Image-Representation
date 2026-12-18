import csv,json
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.autoencoder import Autoencoder
from utils.dataset import load_config,load_fashion_mnist
from utils.corruption import make_mask,add_gaussian_noise
out=Path('docs/member2_report');cfg=load_config()
dataset=load_fashion_mnist(cfg,False,download=False)
x=torch.stack([dataset[i][0] for i in range(8)])
fig,axs=plt.subplots(3,1,figsize=(8,9))
fig2,ax2=plt.subplots(7,8,figsize=(12,10))
for j in range(8):ax2[0,j].imshow(x[j,0],cmap='gray',vmin=0,vmax=1);ax2[0,j].set_title(f'Test ID {j}')
labels=['Original']
for n,(method,name) in enumerate([('AE','ae_seed42'),('DAE','dae_seed42'),('Masked AE','masked_ae_mask0.4_seed42')]):
 rows=list(csv.DictReader(open(Path('results/pretrain')/name/'history.csv')))
 for key,label in [('train_loss','Training'),('validation_loss','Validation')]:axs[n].plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],marker='o',label=label)
 axs[n].set(title=method+' (masked-region MSE)' if n==2 else method+' (full-image MSE)',xlabel='Epoch',ylabel='MSE');axs[n].legend();axs[n].grid(alpha=.2)
 state=torch.load(Path('checkpoints')/(name+'_encoder.pt'),map_location='cpu',weights_only=True)
 assert state['epoch']==10
 model=Autoencoder();model.encoder.load_state_dict(state['encoder_state_dict']);model.decoder.load_state_dict(state['decoder_state_dict']);model.eval()
 g=torch.Generator().manual_seed(242)
 inp=x if n==0 else add_gaussian_noise(x,.25,g) if n==1 else make_mask(x,.4,g)[0]
 with torch.no_grad():pred=model(inp)
 for j in range(8):
  ax2[1+2*n,j].imshow(inp[j,0],cmap='gray',vmin=0,vmax=1);ax2[2+2*n,j].imshow(pred[j,0],cmap='gray',vmin=0,vmax=1)
 labels.extend([method+' input',method+' output'])
for i,row in enumerate(ax2):
 for ax in row:ax.set_xticks([]);ax.set_yticks([])
 row[0].set_ylabel(labels[i])
fig.tight_layout();fig.savefig(out/'convergence.png',dpi=220);plt.close(fig)
fig2.tight_layout();fig2.savefig(out/'test_reconstruction.png',dpi=220);plt.close(fig2)
(out/'figure_metadata.json').write_text(json.dumps({'split':'official test','sample_ids':list(range(8)),'corruption_seed':242,'selection':'first eight samples, no cherry-picking','checkpoint_epochs':[10,10,10]},indent=2))
