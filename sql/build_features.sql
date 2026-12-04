WITH base_stats AS (
    SELECT
        *,
        COALESCE(base_price, 0) AS b_price,
        COALESCE(cand_price, 0) AS c_price,
        AVG(COALESCE(base_price, 0)) OVER (PARTITION BY base_subcategory_name) AS subcat_avg_price,
        CASE WHEN base_category_name = cand_category_name THEN 1 ELSE 0 END AS is_same_category,
        CASE WHEN base_subcategory_name = cand_subcategory_name THEN 1 ELSE 0 END AS is_same_subcategory,
        CASE WHEN COALESCE(base_param1, '') = COALESCE(cand_param1, '') THEN 1 ELSE 0 END AS is_same_param1,
        CASE WHEN COALESCE(base_param2, '') = COALESCE(cand_param2, '') THEN 1 ELSE 0 END AS is_same_param2,
        LENGTH(COALESCE(base_title, '')) AS base_title_len,
        LENGTH(COALESCE(cand_title, '')) AS cand_title_len,
        LENGTH(COALESCE(base_description, '')) AS base_desc_len,
        LENGTH(COALESCE(cand_description, '')) AS cand_desc_len
    FROM raw_pairs
    WHERE base_price > 0 AND cand_price > 0
)
SELECT
    base_item_id,
    cand_item_id,
    COALESCE(base_category_name, 'unknown') AS base_category_name,
    COALESCE(cand_category_name, 'unknown') AS cand_category_name,
    COALESCE(base_subcategory_name, 'unknown') AS base_subcategory_name,
    COALESCE(cand_subcategory_name, 'unknown') AS cand_subcategory_name,
    COALESCE(base_param1, 'unknown') AS base_param1,
    COALESCE(cand_param1, 'unknown') AS cand_param1,
    b_price AS base_price,
    c_price AS cand_price,
    ABS(c_price - b_price) AS abs_price_diff,
    CAST(c_price AS REAL) / b_price AS price_ratio,
    CAST(b_price AS REAL) / NULLIF(subcat_avg_price, 0) AS base_to_subcat_price_ratio,
    COALESCE(base_count_images, 0) AS base_count_images,
    COALESCE(cand_count_images, 0) AS cand_count_images,
    ABS(COALESCE(cand_count_images, 0) - COALESCE(base_count_images, 0)) AS images_count_diff,
    is_same_location,
    is_same_region,
    is_same_category,
    is_same_subcategory,
    is_same_param1,
    is_same_param2,
    base_params_count,
    cand_params_count,
    common_params_keys_count,
    exact_params_matches_count,
    params_jaccard,
    base_title_len,
    cand_title_len,
    base_desc_len,
    cand_desc_len,
    CASE
        WHEN is_same_subcategory = 1
         AND is_same_region = 1
         AND ABS(c_price - b_price) <= 0.30 * b_price
         AND params_jaccard >= 0.50
        THEN 1
        ELSE 0
    END AS target
FROM base_stats;