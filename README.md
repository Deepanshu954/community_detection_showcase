# Community Detection and Information Diffusion

Which groups form in a social network, and does information stay inside them? This Streamlit app answers both questions for 4,039 Facebook users and 88,234 friendships. It also tests an idea: can simulated information flow help to find better groups?

![The 500 best-connected people, colored by community](docs/network.png)

## Results

| Algorithm | Modularity | Communities | Edges inside communities | Containment |
| --- | --: | --: | --: | --: |
| **Louvain** | **0.835** | 15 | 96.1% | 96.1% |
| DW-Louvain (our idea) | 0.833 | 27 | 96.1% | 96.2% |
| Fluid Communities | 0.813 | 15 | 93.1% | 93.2% |
| Greedy Modularity | 0.777 | 13 | 96.1% | 96.0% |
| Label Propagation | 0.737 | 44 | 97.8% | 98.3% |

*Modularity* compares the friendships inside groups with what chance would give. *Containment* is the share of friendships inside groups, counted only between people reached in one simulation.

**What we learned**

- **The idea did not work here.** DW-Louvain runs many simulations, gives friendships a weight by how often both people are reached, and then runs Louvain. It does not beat plain Louvain. A likely reason: one simulation reaches about 70% of this dense network, so most weights are nearly equal.
- **Containment is a weak measure on this network.** It is almost the same as the share of friendships inside groups, which is known without any simulation.

## Run it

```bash
git clone https://github.com/Deepanshu954/community_detection_showcase.git
cd community_detection_showcase
pip install -r requirements.txt
streamlit run app/main.py
```

The app starts with stored results. `python3 precompute.py` calculates all of them again in about two minutes.

## Files

| Folder | Content |
| --- | --- |
| `src/` | The algorithms, the simulation (Independent Cascade model) and the measures |
| `app/` | Streamlit pages: network, communities, simulation, DW-Louvain, results |
| `data/` | The [Facebook dataset from SNAP](https://snap.stanford.edu/data/ego-Facebook.html) and the stored results |
| `precompute.py` | Calculates the stored results |

A course project at Bennett University by Harshit Singh Shakya, Manjeet Singh Jhakar and Deepanshu Chauhan.
