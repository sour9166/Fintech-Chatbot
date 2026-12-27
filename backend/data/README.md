# FinBase Knowledge-Base PDFs

Place the six official ARTH assignment PDF files in this directory:

| File | Category Metadata | Subject |
| --- | --- | --- |
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposits & Wealth Products |
| `sample_2.pdf` | `payments_upi` | Payments, UPI & Refund Settlement |
| `sample_3.pdf` | `credit_cards` | Credit Cards |
| `sample_4.pdf` | `savings_banking` | Savings Accounts & Banking Operations |
| `sample_5.pdf` | `personal_loans` | Personal Loans |
| `sample_6.pdf` | `kyc_security` | KYC, Compliance & Security |

After copying the PDFs here, run from the `backend/` folder:

```bash
python ingest.py
```

The ingestion pipeline hashes each PDF (SHA-256) so re-running is idempotent and will only re-index modified or new files. Pass `--force` to rebuild the entire collection.
