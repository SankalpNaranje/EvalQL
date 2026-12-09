# Golden dataset plan

Source: `data/database.db`, built from the Excel exports in `data/raw/` (AdventureWorks production and purchasing data).

## Tables

| Table | Rows | Meaning |
|---|---|---|
| `Product_Product` | 504 | Product catalog: name, number, color, size, costs, list price, product line, class, style, sell dates |
| `PurchaseOrderDetails_PurchaseOrderDetail` | 8,845 | Purchase order lines: order, due date, product, quantities ordered/received/rejected/stocked, unit price, line total |
| `TransactionHistory_TransactionHistory` | 65,535 | Inventory transactions: product, referenced order, date, type, quantity, actual cost |
| `workOrder_WorkOrder` | 65,535 | Manufacturing work orders: product, ordered/stocked/scrapped quantity, start/end/due dates, scrap reason |
| `workOrderRouting_WorkOrderRouting` | 59,832 | Manufacturing steps per work order: operation sequence, location, scheduled/actual dates, resource hours, planned/actual cost |

Two tables have exactly 65,535 rows, the old Excel row limit, so they are probably truncated exports. Golden results describe the data as loaded, not the full source system.

## Join paths (all verified: every key resolves)

- `*.ProductID` → `Product_Product.ProductID` (from all four other tables)
- `workOrderRouting.WorkOrderID` → `workOrder.WorkOrderID` (routing ProductID always matches the work order's)
- `TransactionHistory.ReferenceOrderID` → `workOrder.WorkOrderID` when `TransactionType = 'W'`
- `TransactionHistory.ReferenceOrderID` → `PurchaseOrderDetail.PurchaseOrderID` when `TransactionType = 'P'`

The database declares no foreign keys, so the model only sees these relationships through column names.

## Data facts that shape the questions

- `MakeFlag` and `FinishedGoodsFlag` store true as 1 and false as 0.
- `Color` (248), `Size`, `ProductLine`, `Class`, `Style`, `Weight` and `ProductSubcategoryID` are often NULL. `DiscontinuedDate` is always NULL.
- `Size` is TEXT and mixes numbers ('38' to '70') with letters ('S', 'M', 'L', 'XL').
- Dates are TEXT in the form `YYYY-MM-DD HH:MM:SS`, so `= '2013-07-31'` matches nothing.
- Codes are upper-case: `TransactionType` P/S/W, `ProductLine` M/R/S/T, `Class` H/M/L, `Style` M/U/W.
- There are no lookup tables for scrap reasons, locations, subcategories, models, vendors, customers or employees. These gaps are used for the unanswerable questions.

## Assumptions to confirm

1. `TransactionType`: P = purchase, S = sale, W = work order. Questions use the raw codes and do not depend on these meanings, except g084, which states the W → work order link explicitly.
2. `ProductLine`: R = road, M = mountain, T = touring, S = standard. Questions use the raw codes.
3. `TransactionHistory.ActualCost` is ambiguous (unit cost or line cost), so no question sums it as a money total.

## Dataset composition

- 107 original questions: 28 easy, 38 medium, 26 hard, 15 extra_hard. Difficulty is the label suggested by `suggest_difficulty` in `src/evalql/evals/datasets/validate.py`.
- 10 unanswerable questions (`answerable: false`, golden SQL `SELECT 'CANNOT_ANSWER' AS result`).
- 10 filter-value traps covering case (g003, g010, g016, g017), 'Silver' vs 'Silver/Black' (g019), integer division (g047), text sizes (g052) and timestamp dates (g053, g054, g055).
- 60 paraphrases: 2 for each of 30 questions, linked through `paraphrase_of`.
- Every ranking question with `order_matters: true` has a tiebreak, and its LIMIT cutoff was checked for ties.
- Every record has `"reviewed": false`. Review it in `data/evals/review_sheet.csv` before trusting the scores.

Check the dataset at any time with `evalql-validate`.
