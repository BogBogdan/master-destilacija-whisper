import matplotlib.pyplot as plt
import numpy as np


kategorije = [
    "5-15 sekundi", 
    "15-30 sekundi", 
    "Preko 30 sekundi"
]


pre_obrade = [44144, 1564, 1842]

finalna_verzija = [44337, 3454, 0]

x = np.arange(len(kategorije))
width = 0.35 

fig, ax = plt.subplots(figsize=(5, 3), dpi=300)

rects1 = ax.bar(x - width/2, pre_obrade, width, label='Pre obrade', color='#94a3b8')
rects2 = ax.bar(x + width/2, finalna_verzija, width, label='Finalna verzija', color='#1e3a8a')

ax.set_ylabel('Broj WAV fajlova (uzoraka)', fontsize=10, fontweight='bold')
ax.set_title('Distribucija trajanja govornih segmenata\npre i nakon sekundarne obrade', fontsize=11, pad=15, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(kategorije, fontsize=9)
ax.legend(fontsize=9)
ax.grid(axis='y', linestyle='--', alpha=0.5)

ax.set_ylim(0, 50000)

def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        if height > 0: 
            ax.annotate(f'{int(height):,}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 poena vertikalnog ofseta
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8, fontweight='bold')
        elif height == 0:
            ax.annotate('0',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8, fontweight='bold', color='#1e3a8a')

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()

plt.show()