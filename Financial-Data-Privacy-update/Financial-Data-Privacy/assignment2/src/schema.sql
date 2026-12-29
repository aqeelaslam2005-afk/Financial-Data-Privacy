CREATE TABLE IF NOT EXISTS public.transactions (
    transaction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bank_id SMALLINT NOT NULL CHECK (bank_id BETWEEN 1 AND 5),
    transaction_amount NUMERIC(12,2) NOT NULL CHECK (transaction_amount >= 0),
    transaction_hour SMALLINT NOT NULL CHECK (transaction_hour BETWEEN 0 AND 23),
    transaction_type VARCHAR(30) NOT NULL,
    is_fraud BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
