#!/bin/bash
set -e
cd "$(dirname "$0")"

# Run after the measurement jobs have finished or stopped.
# Edit these names by hand. All runs, histories and checkpoints are included.
INPUT=Out
ARCHIVE=rate_output.zip
TEMP_ARCHIVE="$ARCHIVE.partial.zip"

if [ ! -d "$INPUT" ]; then
    echo "Output directory not found: $INPUT" >&2
    exit 1
fi

if [ -e "$ARCHIVE" ] || [ -e "$TEMP_ARCHIVE" ]; then
    echo "Archive already exists. Choose another ARCHIVE name." >&2
    exit 1
fi

# Each active measurement process holds its run.lock directory.
# Do not launch or resume jobs while this archive is being created.
for RUN in "$INPUT"/run_*; do
    if [ -e "$RUN/run.lock" ]; then
        echo "Run is locked: $RUN. Stop its job before archiving." >&2
        exit 1
    fi
done

# Fast, lossless compression; original files are kept.
# Use a zip installation with ZIP64 support for archives larger than 4 GB.
zip -q -r -1 "$TEMP_ARCHIVE" "$INPUT"
mv "$TEMP_ARCHIVE" "$ARCHIVE"
echo "Saved $ARCHIVE"
