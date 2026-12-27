import lightkurve as lk

search = lk.search_lightcurve("Kepler-90", mission="Kepler", author="Kepler", exptime=1800)
lc = search.download_all().stitch().remove_outliers().flatten(window_length=401)

period = 14.44912
epoch = 55643.8488
folded = lc.fold(period=period, epoch_time=epoch)

ax = folded.plot(alpha=0.25, label="Cadences")
folded.bin(time_bin_size=0.02).plot(ax=ax, color="black", linewidth=2, label="Binned")
fig = ax.get_figure()
fig.savefig("kepler90i_folded.png", dpi=150, bbox_inches="tight")
print("Saved kepler90i_folded.png")
