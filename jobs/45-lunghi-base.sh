#!/bin/bash
# Uscita dai giri a vuoto lunghi, quelli veri del sondaggio e quelli indotti con blocchi di piu' righe.
source tools/setup.sh room std base swift
tools/lunghi_job.sh base qwen4-35b.zdram
