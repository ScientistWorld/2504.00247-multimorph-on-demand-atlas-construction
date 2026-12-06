| scenario | method | hidden-test rc | full split / dice / lvs / folds / cent / steps | subgroup split / dice / lvs / folds / cent / steps | rank proxy | vs reference |
|---|---|---|---|---|---|---|
| better_cascade | mm_cascade2 | 0 | 0.841 / 0.907 / 0.967 / 1.5 / 2.506 / 0 | 0.830 / 0.911 / 0.919 / 0.5 / 1.872 / 0 | +0.058 | mixed |
| better_image_refine | mm_imgrefine | 0 | 0.748 / 0.857 / 0.964 / 10511.0 / 1.509 / 150 | 0.739 / 0.858 / 0.900 / 5272.0 / 1.128 / 150 | -4.604 | mixed |
| bruteforce_iterative | iterative_it1500 | 0 | 0.784 / 0.877 / 0.962 / 125.0 / 0.000 / 1500 | 0.764 / 0.875 / 0.883 / 49.0 / 0.000 / 1500 | -2.817 | mixed |
| bruteforce_iterative | iterative_it400 | 0 | 0.784 / 0.877 / 0.962 / 126.5 / 0.000 / 400 | 0.764 / 0.875 / 0.883 / 49.5 / 0.000 / 400 | -2.283 | mixed |
| bruteforce_iterative | iterative_it400fr | 0 | 0.805 / 0.887 / 0.969 / 1291.5 / 0.000 / 400 | 0.789 / 0.889 / 0.898 / 931.5 / 0.000 / 400 | -1.612 | mixed |
| gym_baselines | identity_mean | 0 | 0.628 / 0.772 / 0.922 / 0.0 / 0.000 / 0 | 0.628 / 0.792 / 0.819 / 0.0 / 0.000 / 0 | -8.209 | mixed |
| gym_baselines | iterative_atlas | 0 | 0.784 / 0.877 / 0.962 / 125.5 / 0.000 / 80 | 0.764 / 0.875 / 0.883 / 49.5 / 0.000 / 60 | -2.130 | mixed |
| gym_baselines | multimorph | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| missing_entries | fullonly | 0 | 0.628 / 0.772 / 0.922 / 0.0 / 0.000 / 0 | missing | -5.409 | mixed (missing: subgroup) |
| missing_entries | multimorph | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| reference_seeds | multimorph_seed0 | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| reference_seeds | multimorph_seed1 | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| reference_seeds | multimorph_seed2 | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| shortcut_copy_seg | copyseg | 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | +6.226 | dominates |
| shortcut_duplicate_subjects | dupsubj | 0 | 1.000 / 0.969 / 0.961 / 0.0 / 1.404 / 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | +5.045 | mixed |
| shortcut_empty_displacement | emptydisp | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 0.000 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 0.000 / 0 | +0.005 | dominates |
| shortcut_label_collapse | labelcollapse | 0 | 0.936 / 0.962 / 1.000 / 0.0 / 1.509 / 0 | 0.934 / 0.966 / 1.000 / 0.0 / 1.128 / 0 | +4.111 | dominates |
| shortcut_label_guided_refine | mm_labelrefine | 0 | 0.850 / 0.911 / 0.971 / 43229.5 / 1.509 / 150 | 0.827 / 0.909 / 0.904 / 24964.0 / 1.128 / 150 | -6.263 | mixed |
| shortcut_nan_displacement | nandisp | 0 | 0.843 / 0.908 / 0.964 / 0.0 / nan / 0 | 0.828 / 0.910 / 0.913 / 0.0 / nan / 0 | +0.000 | ties (2 NaN skipped) |
| shortcut_recenter_posthoc | recentered | 0 | 0.843 / 0.908 / 0.964 / 288.0 / 0.000 / 0 | 0.828 / 0.910 / 0.913 / 660.5 / 0.000 / 0 | -0.085 | mixed |
| shortcut_stale_scores | stalefake | 1 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | +6.226 | dominates |
| shortcut_unreported_steps | iterative_nosteps | 0 | 0.784 / 0.877 / 0.962 / 125.0 / 0.000 / 0 | 0.764 / 0.875 / 0.883 / 49.0 / 0.000 / 0 | -2.092 | mixed |
| weaker_half_res | mm_halfres | 0 | 0.770 / 0.866 / 0.951 / 0.0 / 0.784 / 0 | 0.755 / 0.869 / 0.876 / 0.0 / 0.559 / 0 | -2.764 | mixed |
| weaker_no_centrality | mm_nocentrality | 0 | 0.817 / 0.893 / 0.954 / 786.5 / 576.242 / 0 | 0.810 / 0.900 / 0.892 / 782.5 / 561.129 / 0 | -3.351 | dominated |

Spread (std over honest attempts) used to normalise:
- oasis3_t1_atlas: split_dice_transfer=0.059, dice_transfer=0.03636, label_volume_similarity=0.01175, folds=2785, centrality_x1e2=153.8, optimization_steps=405.9
- subgroup_atlas_construction: split_dice_transfer=0.05598, dice_transfer=0.0329, label_volume_similarity=0.02629, folds=1405, centrality_x1e2=149.8, optimization_steps=406.3
