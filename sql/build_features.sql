-- TASK-006C: retrospective Train mart from the single processed table.
-- Parameters: Parquet path, approved first Train week, approved last Train week.
-- Decision-time availability remains unverified; this query is not for production.
SELECT
    case_id,
    date_decision,
    MONTH,
    WEEK_NUM,
    target,
    maxdpdfrom6mto36m_3546853P,
    maxdpdlast12m_727P,
    maxdpdlast24m_143P,
    maxdpdlast3m_392P,
    maxdpdlast6m_474P,
    numinstls_657L,
    credamount_770A,
    numactivecreds_622L,
    avgdbddpdlast24m_3658932P,
    maxdbddpdlast1m_3658939P,
    maxdbddpdtollast12m_3658940P,
    maxdbddpdtollast6m_4187119P,
    numinstpaidlate1d_3546852L,
    numberofqueries_373L,
    days120_123L,
    days180_256L,
    days30_165L,
    days90_310L,
    mainoccupationinc_384A,
    CAST(CASE WHEN maxdpdlast12m_727P IS NULL THEN 1 ELSE 0 END AS TINYINT)
        AS dpd_last12m_missing,
    CAST(CASE WHEN maxdbddpdlast1m_3658939P IS NULL THEN 1 ELSE 0 END AS TINYINT)
        AS dpd_last1m_missing,
    CAST(
        CASE
            WHEN maxdbddpdlast1m_3658939P IS NULL THEN NULL
            WHEN maxdbddpdlast1m_3658939P = -1 THEN 1
            ELSE 0
        END AS TINYINT
    ) AS dpd_last1m_minus_one,
    CASE
        WHEN credamount_770A IS NOT NULL
            AND isfinite(credamount_770A)
            AND credamount_770A >= 0
        THEN ln(1.0 + credamount_770A)
        ELSE NULL
    END AS log1p_requested_amount
FROM read_parquet(?)
WHERE WEEK_NUM BETWEEN ? AND ?
ORDER BY case_id;
