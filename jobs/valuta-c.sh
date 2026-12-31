#!/bin/bash
# Piu' strati insieme
source tools/setup.sh std base swift
tools/valuta_job.sh "tutti=32:r16_l10,34:r16_l10,35:r16_l10,36:r16_l10,37:r16_l10,38:r16_l10,39:r16_l10;tutti_l100=32:r16_l100,34:r16_l100,35:r16_l100,36:r16_l100,37:r16_l100,38:r16_l100,39:r16_l100;tutti_l1=32:r16_l1,34:r16_l1,35:r16_l1,36:r16_l1,37:r16_l1,38:r16_l1,39:r16_l1;ultimi3=37:r16_l10,38:r16_l10,39:r16_l10;ultimi2=38:r16_l10,39:r16_l10;attenzione=35:r16_l10,39:r16_l10;ricorrenze=32:r16_l10,34:r16_l10,36:r16_l10,37:r16_l10,38:r16_l10;tutti_r8=32:r8_l10,34:r8_l10,35:r8_l10,36:r8_l10,37:r8_l10,38:r8_l10,39:r8_l10;tutti_r32=32:r32_l10,34:r32_l10,35:r32_l10,36:r32_l10,37:r32_l10,38:r32_l10,39:r32_l10"
