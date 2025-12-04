#!/bin/bash

# Define start and end years
START_YEAR=2024
END_YEAR=2025

# Convert dates to Unix timestamps (in milliseconds)
START_TIMESTAMP=$(($(date -d "${START_YEAR}-01-01T00:00:00" +%s) * 1000))
END_TIMESTAMP=$(($(date -d "${END_YEAR}-12-31T23:59:59" +%s) * 1000))

# Run the program 1150 times
for i in $(seq 1 1150); do
    # Generate a random timestamp in milliseconds across the entire range
    RANDOM_TIMESTAMP_MS=$(awk -v min="$START_TIMESTAMP" -v max="$END_TIMESTAMP" 'BEGIN{srand(); print int(min+rand()*(max-min+1))}')

    # Generate a random start index between 0 and 996 using shuf
    RANDOM_START=$(shuf -i 128-412 -n 1)

    # Run the Python program with the generated values
    
    python indlh.py \
        --symbol ETHUSDT \
        --interval 4h \
        --output val5 \
        --start "$RANDOM_START" \
        --count 2 \
        --from_timestamp "$RANDOM_TIMESTAMP_MS" 

    # python ind6.py \
    #     --symbol BTCUSDT \
    #    --interval 4h \
    #    --from_timestamp "$RANDOM_TIMESTAMP_MS" 


    # python ind4.py \
    #    --symbol BTCUSDT \
    #    --interval 4h \
    #    --out-bin train.bin \
    #    --bins 999 \
    #    --from-timestamp "$RANDOM_TIMESTAMP_MS" 

    # Echo the values used (for logging/debugging)
    echo "Iteration $i | Start index: $RANDOM_START | Timestamp: $RANDOM_TIMESTAMP_MS"

    # Optional: add a small delay to avoid system overload
    sleep 0.1
done
