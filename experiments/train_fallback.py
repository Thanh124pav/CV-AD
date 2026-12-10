from train_heads import train
for seed in [2,3,5]:
 for region in ['zero','multiscale']:train(12,region,'expanded',seed,80)
