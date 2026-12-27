import lightkurve as lk

search = lk.search_lightcurve("Kepler-90", mission="Kepler", author="Kepler", exptime=1800)
print(search)

lc = search[0].download()
ax = lc.normalize().plot()
fig = ax.get_figure()
fig.savefig("kepler90_q0.png", dpi=150, bbox_inches="tight")
print("Saved kepler90_q0.png")
