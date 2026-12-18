from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
plt.rcParams['svg.fonttype']='path'
fig,ax=plt.subplots(figsize=(15,8))
ax.set_xlim(0,15);ax.set_ylim(0,8);ax.axis('off')
def box(x,y,w,h,text,color='#edf3fa',size=12):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.10',facecolor=color,edgecolor='#34495e',linewidth=1.3))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.6)
def arrow(a,b,label=None,rad=0):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=16,color='#34495e',linewidth=1.5,connectionstyle=f'arc3,rad={rad}'))
 if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.16,label,ha='center',fontsize=10)
ax.text(7.5,7.65,'AE、DAE 与 Masked AE 的共享重建结构',ha='center',fontsize=20,weight='bold')
box(.25,5.65,1.7,1.1,'原始图像 x\n1 × 28 × 28')
box(2.6,5.4,3.7,1.6,'输入构造 T\nAE：保留原图\nDAE：加噪声并裁剪\nMasked AE：4 × 4 块遮挡',size=11)
box(7,5.65,3.25,1.1,'共享 CNN 编码器\n两层卷积／池化 + 全连接')
box(11,5.65,2.6,1.1,'特征向量 z\n128 维')
arrow((1.95,6.2),(2.6,6.2));arrow((6.3,6.2),(7,6.2));arrow((10.25,6.2),(11,6.2))
box(10.9,3.25,3.5,1.2,'Linear：128 → 3136\nReLU + Reshape\n64 × 7 × 7',size=11)
box(6.55,3.25,3.5,1.2,'转置卷积：64 → 32 通道\n核 4 × 4，步长 2，填充 1\nReLU；输出 32 × 14 × 14',size=11)
box(2.2,3.25,3.5,1.2,'转置卷积：32 → 1 通道\n核 4 × 4，步长 2，填充 1\nSigmoid；输出 1 × 28 × 28',size=11)
arrow((12.3,5.65),(12.3,4.45));arrow((10.9,3.85),(10.05,3.85));arrow((6.55,3.85),(5.7,3.85))
ax.text(8.3,4.72,'共享解码器（从右向左）',ha='center',fontsize=12,color='#34495e')
box(2.2,1.2,3.5,1.05,'重建图像 $\hat{x}$\n像素范围 [0, 1]')
arrow((3.95,3.25),(3.95,2.25))
box(7.15,1.05,4.65,1.35,'重建损失\nAE / DAE：全图 MSE\nMasked AE：仅遮挡区域 MSE',color='#fff2dc',size=12)
arrow((5.7,1.72),(7.15,1.72),'预测')
# Ground-truth bypass keeps clear of model boxes.
ax.plot([1.05,1.05,6.65,6.65],[5.65,.65,.65,1.3],color='#34495e',linewidth=1.5)
arrow((6.65,1.3),(7.15,1.3))
ax.text(3.8,.36,'原图 x 作为重建目标（不使用类别标签）',ha='center',fontsize=11)
box(12.35,1.05,2.15,1.35,'掩码 M\n1 表示遮挡\n仅 Masked AE',color='#fff2dc',size=11)
arrow((12.35,1.72),(11.8,1.72))
ax.text(7.5,-.1,'预训练同时更新编码器与解码器；下游分类仅保留编码器。掩码 M 由输入构造步骤生成。',ha='center',fontsize=11)
fig.tight_layout()
out=Path('docs/member2_report')
for ext in ('png','svg','pdf'):fig.savefig(out/f'reconstruction_architecture.{ext}',dpi=250,bbox_inches='tight',facecolor='white')

