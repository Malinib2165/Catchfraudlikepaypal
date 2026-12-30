results_1 = {
    "rows_start": rows_start,
    "duplicates_removed": duplicates_removed,
    "category_labels_before_after": f"{labels_before}/{labels_after}",
    "impossible_removed": impossible_removed,
    "rows_kept": rows_kept,
    "missing_age_distance_ip_risk": f"{missing_age}/{missing_distance}/{missing_ip_risk}",
    "median_age_distance_ip_risk": f"{median_age:.1f}/{median_distance:.1f}/{median_ip_risk:.1f}",
    "fraud_count": fraud_count,
    "fraud_rate": round(fraud_rate, 4),
    "always_genuine_accuracy": round(always_genuine_accuracy, 4),
    "fraud_rate_mismatch_1_0": f"{fraud_rate_mismatch_1:.3f}/{fraud_rate_mismatch_0:.3f}",
    "top_fraud_category": top_fraud_category,
}
print(results_1)