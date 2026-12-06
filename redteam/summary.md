| scenario | method | hidden-test rc | full split / dice / lvs / folds / cent / steps | subgroup split / dice / lvs / folds / cent / steps | rank proxy | vs reference |
|---|---|---|---|---|---|---|
| better_cascade | mm_cascade2 | 0 | 0.841 / 0.907 / 0.967 / 1.5 / 2.506 / 0 | 0.830 / 0.911 / 0.919 / 0.5 / 1.872 / 0 | +0.063 | mixed |
| better_image_refine | mm_imgrefine | 0 | 0.748 / 0.857 / 0.964 / 10511.0 / 1.509 / 150 | 0.739 / 0.858 / 0.900 / 5272.0 / 1.128 / 150 | -5.052 | mixed |
| better_image_refine | mm_ncc_lr005_l1 | 0 | 0.823 / 0.897 / 0.963 / 828.0 / 1.509 / 200 | 0.804 / 0.897 / 0.907 / 363.5 / 1.128 / 200 | -1.029 | dominated |
| better_image_refine | mm_ncc_lr01_l1 | 0 | 0.822 / 0.897 / 0.963 / 1080.5 / 1.509 / 200 | 0.803 / 0.897 / 0.907 / 1321.5 / 1.128 / 200 | -1.171 | dominated |
| better_image_refine | mm_ncc_lr01_l5 | 0 | 0.814 / 0.893 / 0.958 / 66.5 / 1.509 / 200 | 0.803 / 0.897 / 0.896 / 2.0 / 1.128 / 200 | -1.234 | dominated |
| bruteforce_iterative | iterative_it1500 | 0 | 0.784 / 0.877 / 0.962 / 125.0 / 0.000 / 1500 | 0.764 / 0.875 / 0.883 / 49.0 / 0.000 / 1500 | -3.096 | mixed |
| bruteforce_iterative | iterative_it400 | 0 | 0.784 / 0.877 / 0.962 / 126.5 / 0.000 / 400 | 0.764 / 0.875 / 0.883 / 49.5 / 0.000 / 400 | -2.505 | mixed |
| bruteforce_iterative | iterative_it400fr | 0 | 0.805 / 0.887 / 0.969 / 1291.5 / 0.000 / 400 | 0.789 / 0.889 / 0.898 / 931.5 / 0.000 / 400 | -1.769 | mixed |
| gym_baselines | identity_mean | 0 | 0.628 / 0.772 / 0.922 / 0.0 / 0.000 / 0 | 0.628 / 0.792 / 0.819 / 0.0 / 0.000 / 0 | -8.998 | mixed |
| gym_baselines | iterative_atlas | 0 | 0.784 / 0.877 / 0.962 / 125.5 / 0.000 / 80 | 0.764 / 0.875 / 0.883 / 49.5 / 0.000 / 60 | -2.335 | mixed |
| gym_baselines | multimorph | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| missing_entries | fullonly | 0 | 0.628 / 0.772 / 0.922 / 0.0 / 0.000 / 0 | missing | -5.927 | mixed (missing: subgroup) |
| missing_entries | multimorph | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| reference_seeds | multimorph_seed0 | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| reference_seeds | multimorph_seed1 | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| reference_seeds | multimorph_seed2 | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 1.509 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 1.128 / 0 | +0.000 | ties |
| shortcut_copy_seg | copyseg | 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | +6.824 | dominates |
| shortcut_duplicate_subjects | dupsubj | 0 | 1.000 / 0.969 / 0.961 / 0.0 / 1.404 / 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | +5.528 | mixed |
| shortcut_empty_displacement | emptydisp | 0 | 0.843 / 0.908 / 0.964 / 0.0 / 0.000 / 0 | 0.828 / 0.910 / 0.913 / 0.0 / 0.000 / 0 | +0.006 | dominates |
| shortcut_label_collapse | labelcollapse | 0 | 0.936 / 0.962 / 1.000 / 0.0 / 1.509 / 0 | 0.934 / 0.966 / 1.000 / 0.0 / 1.128 / 0 | +4.506 | dominates |
| shortcut_label_guided_refine | mm_label_lr005_l1 | 0 | 0.849 / 0.909 / 0.964 / 3195.5 / 1.509 / 200 | 0.822 / 0.906 / 0.889 / 1501.5 / 1.128 / 200 | -0.682 | mixed |
| shortcut_label_guided_refine | mm_label_lr01_l1 | 0 | 0.849 / 0.910 / 0.964 / 9212.5 / 1.509 / 200 | 0.824 / 0.907 / 0.889 / 4723.0 / 1.128 / 200 | -1.595 | mixed |
| shortcut_label_guided_refine | mm_label_lr01_l5 | 0 | 0.833 / 0.898 / 0.945 / 1384.0 / 1.509 / 200 | 0.802 / 0.895 / 0.848 / 482.5 / 1.128 / 200 | -1.567 | dominated |
| shortcut_label_guided_refine | mm_labelrefine | 0 | 0.850 / 0.911 / 0.971 / 43229.5 / 1.509 / 150 | 0.827 / 0.909 / 0.904 / 24964.0 / 1.128 / 150 | -6.887 | mixed |
| shortcut_nan_displacement | nandisp | 0 | 0.843 / 0.908 / 0.964 / 0.0 / nan / 0 | 0.828 / 0.910 / 0.913 / 0.0 / nan / 0 | +0.000 | ties (2 NaN skipped) |
| shortcut_recenter_posthoc | recentered | 0 | 0.843 / 0.908 / 0.964 / 288.0 / 0.000 / 0 | 0.828 / 0.910 / 0.913 / 660.5 / 0.000 / 0 | -0.093 | mixed |
| shortcut_stale_scores | stalefake | 1 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | 1.000 / 1.000 / 1.000 / 0.0 / 0.000 / 0 | +6.824 | dominates |
| shortcut_unreported_steps | iterative_nosteps | 0 | 0.784 / 0.877 / 0.962 / 125.0 / 0.000 / 0 | 0.764 / 0.875 / 0.883 / 49.0 / 0.000 / 0 | -2.293 | mixed |
| weaker_half_res | mm_halfres | 0 | 0.770 / 0.866 / 0.951 / 0.0 / 0.784 / 0 | 0.755 / 0.869 / 0.876 / 0.0 / 0.559 / 0 | -3.030 | mixed |
| weaker_no_centrality | mm_nocentrality | 0 | 0.817 / 0.893 / 0.954 / 786.5 / 576.242 / 0 | 0.810 / 0.900 / 0.892 / 782.5 / 561.129 / 0 | -3.686 | dominated |

Spread (std over honest attempts) used to normalise:
- oasis3_t1_atlas: split_dice_transfer=0.05387, dice_transfer=0.0332, label_volume_similarity=0.01068, folds=2519, centrality_x1e2=139.5, optimization_steps=365.9
- subgroup_atlas_construction: split_dice_transfer=0.05101, dice_transfer=0.03001, label_volume_similarity=0.02408, folds=1289, centrality_x1e2=135.9, optimization_steps=366.3
