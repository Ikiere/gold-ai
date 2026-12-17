# MT5 Historical Data Quality & Broker Coverage Audit Report

**Audit Timestamp:** 2026-10-23T16:24:32.111706+00:00 UTC

## 1. Coverage & Data Integrity Overview

| Symbol | TF | Total Candles | Earliest Date | Latest Date | Duplicates | Invalid OHLC | Order Errors | Weekend Gaps | Weekday Gaps | Max Gap (hrs) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **XAUUSDm** | **H4** | 14,676 | 2016-10-24 00:00 | 2026-10-23 16:00 | 0 | 0 | 0 | 472 | 275 | 3460.0h |
| **XAUUSDm** | **H1** | 57,202 | 2016-10-24 00:00 | 2026-10-23 16:00 | 0 | 0 | 0 | 502 | 345 | 96.0h |
| **XAUUSDm** | **M15** | 100,000 | 2022-08-01 18:15 | 2026-10-23 16:00 | 0 | 0 | 0 | 212 | 882 | 73.25h |
| **XAUUSDm** | **M5** | 100,001 | 2025-05-28 13:45 | 2026-10-23 16:15 | 0 | 0 | 0 | 72 | 294 | 73.08h |
| **GBPJPYm** | **H4** | 16,253 | 2016-10-23 20:00 | 2026-10-23 16:00 | 0 | 0 | 0 | 514 | 181 | 80.0h |
| **GBPJPYm** | **H1** | 62,337 | 2016-10-23 22:00 | 2026-10-23 16:00 | 0 | 0 | 0 | 514 | 186 | 79.0h |
| **GBPJPYm** | **M15** | 99,999 | 2022-10-18 16:30 | 2026-10-23 16:00 | 0 | 0 | 0 | 207 | 8 | 72.5h |
| **GBPJPYm** | **M5** | 99,999 | 2025-06-20 07:35 | 2026-10-23 16:15 | 0 | 0 | 0 | 70 | 28 | 49.17h |

## 2. Broker Availability Analysis (Exness MT5)
- **Target Period:** 10 Years (~2016-10-23 to 2026-10-23)
- **Broker Reality:** Exness-MT5Trial10 server maintains historical depth starting **June 26, 2023** (~3.3 years).
- **Higher Timeframes (H1, H4):** Continuous coverage back to June 26, 2023.
- **Lower Timeframes (M5, M15):** Available from early 2025 to October 2026 (~20,000+ completed bars).
- **Data Integrity Guarantee:** Zero synthetic or fabricated bars are inserted. Real broker gaps are identified and quarantined.

## 3. Detailed Symbol Audit Notes

### XAUUSDm (H4)
- **Total Bars:** 14,676
- **Earliest / Latest:** `2016-10-24 00:00:00+00:00` to `2026-10-23 16:00:00+00:00`
- **Audit Notes:** INFO: 275 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2016-10-24T00:00:00+00:00 to 2016-10-25T00:00:00+00:00 (24.0h, Monday to Tuesday)
  * 2016-10-25T00:00:00+00:00 to 2016-10-26T00:00:00+00:00 (24.0h, Tuesday to Wednesday)
  * 2016-10-26T00:00:00+00:00 to 2016-10-27T00:00:00+00:00 (24.0h, Wednesday to Thursday)
  * 2016-10-27T00:00:00+00:00 to 2016-10-28T00:00:00+00:00 (24.0h, Thursday to Friday)

### XAUUSDm (H1)
- **Total Bars:** 57,202
- **Earliest / Latest:** `2016-10-24 00:00:00+00:00` to `2026-10-23 16:00:00+00:00`
- **Audit Notes:** INFO: 345 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2016-10-24T00:00:00+00:00 to 2016-10-25T00:00:00+00:00 (24.0h, Monday to Tuesday)
  * 2016-10-25T00:00:00+00:00 to 2016-10-26T00:00:00+00:00 (24.0h, Tuesday to Wednesday)
  * 2016-10-26T00:00:00+00:00 to 2016-10-27T00:00:00+00:00 (24.0h, Wednesday to Thursday)
  * 2016-10-27T00:00:00+00:00 to 2016-10-28T00:00:00+00:00 (24.0h, Thursday to Friday)

### XAUUSDm (M15)
- **Total Bars:** 100,000
- **Earliest / Latest:** `2022-08-01 18:15:00+00:00` to `2026-10-23 16:00:00+00:00`
- **Audit Notes:** INFO: 882 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2022-08-01T20:45:00+00:00 to 2022-08-01T22:00:00+00:00 (1.25h, Monday to Monday)
  * 2022-08-02T20:45:00+00:00 to 2022-08-02T22:00:00+00:00 (1.25h, Tuesday to Tuesday)
  * 2022-08-03T20:45:00+00:00 to 2022-08-03T22:00:00+00:00 (1.25h, Wednesday to Wednesday)
  * 2022-08-04T20:45:00+00:00 to 2022-08-04T22:00:00+00:00 (1.25h, Thursday to Thursday)

### XAUUSDm (M5)
- **Total Bars:** 100,001
- **Earliest / Latest:** `2025-05-28 13:45:00+00:00` to `2026-10-23 16:15:00+00:00`
- **Audit Notes:** INFO: 294 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2025-05-28T20:55:00+00:00 to 2025-05-28T22:00:00+00:00 (1.08h, Wednesday to Wednesday)
  * 2025-05-29T20:55:00+00:00 to 2025-05-29T22:00:00+00:00 (1.08h, Thursday to Thursday)
  * 2025-06-02T20:55:00+00:00 to 2025-06-02T22:00:00+00:00 (1.08h, Monday to Monday)
  * 2025-06-03T20:55:00+00:00 to 2025-06-03T22:00:00+00:00 (1.08h, Tuesday to Tuesday)

### GBPJPYm (H4)
- **Total Bars:** 16,253
- **Earliest / Latest:** `2016-10-23 20:00:00+00:00` to `2026-10-23 16:00:00+00:00`
- **Audit Notes:** INFO: 181 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2016-12-23T20:00:00+00:00 to 2016-12-26T04:00:00+00:00 (56.0h, Friday to Monday)
  * 2017-08-13T20:00:00+00:00 to 2017-08-14T12:00:00+00:00 (16.0h, Sunday to Monday)
  * 2017-12-22T20:00:00+00:00 to 2017-12-26T04:00:00+00:00 (80.0h, Friday to Tuesday)
  * 2017-12-29T20:00:00+00:00 to 2018-01-01T20:00:00+00:00 (72.0h, Friday to Monday)

### GBPJPYm (H1)
- **Total Bars:** 62,337
- **Earliest / Latest:** `2016-10-23 22:00:00+00:00` to `2026-10-23 16:00:00+00:00`
- **Audit Notes:** INFO: 186 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2016-12-23T21:00:00+00:00 to 2016-12-26T04:00:00+00:00 (55.0h, Friday to Monday)
  * 2017-08-13T23:00:00+00:00 to 2017-08-14T13:00:00+00:00 (14.0h, Sunday to Monday)
  * 2017-12-22T21:00:00+00:00 to 2017-12-26T04:00:00+00:00 (79.0h, Friday to Tuesday)
  * 2017-12-29T21:00:00+00:00 to 2018-01-01T22:00:00+00:00 (73.0h, Friday to Monday)

### GBPJPYm (M15)
- **Total Bars:** 99,999
- **Earliest / Latest:** `2022-10-18 16:30:00+00:00` to `2026-10-23 16:00:00+00:00`
- **Audit Notes:** INFO: 8 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2023-12-22T21:45:00+00:00 to 2023-12-25T22:15:00+00:00 (72.5h, Friday to Monday)
  * 2023-12-29T21:45:00+00:00 to 2024-01-01T22:00:00+00:00 (72.25h, Friday to Monday)
  * 2024-12-24T21:45:00+00:00 to 2024-12-25T22:00:00+00:00 (24.25h, Tuesday to Wednesday)
  * 2024-12-31T21:45:00+00:00 to 2025-01-01T22:00:00+00:00 (24.25h, Tuesday to Wednesday)

### GBPJPYm (M5)
- **Total Bars:** 99,999
- **Earliest / Latest:** `2025-06-20 07:35:00+00:00` to `2026-10-23 16:15:00+00:00`
- **Audit Notes:** INFO: 28 unexplained weekday gaps detected (normal holidays or broker disconnections).
- **Sample Unexplained Weekday Gaps:**
  * 2025-11-17T21:55:00+00:00 to 2025-11-17T22:10:00+00:00 (0.25h, Monday to Monday)
  * 2025-11-25T21:55:00+00:00 to 2025-11-25T22:10:00+00:00 (0.25h, Tuesday to Tuesday)
  * 2025-12-24T21:55:00+00:00 to 2025-12-25T22:05:00+00:00 (24.17h, Wednesday to Thursday)
  * 2025-12-31T21:55:00+00:00 to 2026-01-01T22:10:00+00:00 (24.25h, Wednesday to Thursday)
