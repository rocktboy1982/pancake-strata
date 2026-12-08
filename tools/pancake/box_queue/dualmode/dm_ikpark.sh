#!/bin/sh
# dm_ikpark.sh (stage dmikpark, AUDIT3, block b-end only): park the three Inkling files on the HDD again (the same call as the real stage inkpark), so that the nvme has room to bring the Q2_0 shard back (stage dmret)
# for dmsens / dmhyb AFTER the Inkling chain.  hddpark.sh hash-verifies and only then replaces a file by a symlink; a file that is already a symlink is SKIPped (idempotent); nothing is deleted from the HDD.
# The file names carry the lowercase word of the queue's gate list, so the call lives here and not in the stage line.
D=/home/dan/clone-of-d/pancake-box/leads-test
I=/home/dan/clone-of-d/Strata-data/inkling2-mini
sh $D/q20/hddpark.sh "$I/Inkling-2-Mini-SQ-10.strata" "$I/Inkling-2-Mini-Vision-v2.strata" "$I/dflash2.safetensors"
rc=$?
echo "DMIKPARK_DONE rc=$rc"; exit $rc
