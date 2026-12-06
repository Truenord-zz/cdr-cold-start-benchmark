import argparse
import os
import numpy as np
import pandas as pd
from scipy.stats import tukey_hsd

def model_name_from_path(path):
    file_name = os.path.basename(path)
    name_parts = file_name.split("__")
    
    if len(name_parts) < 2:
        return os.path.splitext(file_name)[0]
    
    return name_parts[1]

def load_per_user_scores(paths_per_model, metric="NDCG@10", segment=None):
    scores_dict = {}
    
    for model_name, path in paths_per_model.items():
        df = pd.read_csv(path)
        
        # segment logic
        if segment is not None:
            df = df[df["segment"] == segment]
            
        # uid as index 
        df = df.set_index("uid")
        scores_dict[model_name] = df[metric]

    all_scores = pd.DataFrame(scores_dict)
    shared_scores = all_scores.dropna() # drop users that doesnt overlap, should be 0
    # needs refactor hard, above line i sstupid TODO            
    dropped_users = len(all_scores) - len(shared_scores)
    if dropped_users > 0:
        print(f"{dropped_users} brugere blev sorteret fra, da de ikke testede alle modeller")
        
    return shared_scores

def tukey_range_test(scores, alpha=0.05): # def 0.05 for h_0
    # cols become list of arrays for scipy
    model_names = list(scores.columns)
    data_groups = [scores[model].to_numpy() for model in model_names]
    
    # scipy
    test_result = tukey_hsd(*data_groups)
    
    rows = []
    num_models = len(model_names)
    
    for i in range(num_models):
        for j in range(i + 1, num_models):
            model_a = model_names[i]
            model_b = model_names[j]
            
            mean_a = scores[model_a].mean()
            mean_b = scores[model_b].mean()
            mean_diff = mean_a - mean_b
            
            # scipy gives p value
            p_val = test_result.pvalue[i, j]
            
            # scipy gives conf interval , we so emp upper and lower bound
            conf_int = test_result.confidence_interval(confidence_level=1-alpha)
            lower_bound = conf_int.low[i, j]
            upper_bound = conf_int.high[i, j]
            
            rows.append({
                "model_a": model_a,
                "model_b": model_b,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "mean_difference": mean_diff,
                "lower": lower_bound,
                "upper": upper_bound,
                "p_value": p_val, # hmm tænke tænke
                "significant": p_val < alpha # test, alpha is set as arg default is 0.05
            })
    return pd.DataFrame(rows)

def main():
    # config args from terminal
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Stier til CSV filer")
    parser.add_argument("--metric", default="NDCG@10")
    parser.add_argument("--segment", default=None)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    # dict with model name key to file path value
    paths_per_model = {}
    for path in args.paths:
        name = model_name_from_path(path)
        paths_per_model[name] = path

    # get data
    scores = load_per_user_scores(paths_per_model, args.metric, args.segment)
    print(f"{len(scores)} brugere, {len(scores.columns)} modeller, metric: {args.metric}")

    # run test and pretty print
    results_df = tukey_range_test(scores, args.alpha)
    print(results_df.round(4).to_string(index=False))

if __name__ == "__main__":
    main()