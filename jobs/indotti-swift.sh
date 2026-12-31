#!/bin/bash
# Uscita dai loop indotti: swift
source tools/setup.sh std base swift
tools/indotti_job.sh swift swift-qwen4-35b.zdram
