#!/bin/bash
# Uscita dai giri a vuoto lunghi, quelli veri del sondaggio e quelli indotti con blocchi di piu' righe.
source tools/setup.sh room std base swift argo1
tools/lunghi_job.sh argo1 qwen4-35b-argo.zdram
