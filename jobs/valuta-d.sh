#!/bin/bash
# Piu' strati insieme con la correzione ridotta: ogni parte e' stimata da sola, insieme possono correggere due volte
source tools/setup.sh std base swift
tools/valuta_job.sh "tutti_mezzo=32:r16_l10*0.5,34:r16_l10*0.5,35:r16_l10*0.5,36:r16_l10*0.5,37:r16_l10*0.5,38:r16_l10*0.5,39:r16_l10*0.5;tutti_quarto=32:r16_l10*0.25,34:r16_l10*0.25,35:r16_l10*0.25,36:r16_l10*0.25,37:r16_l10*0.25,38:r16_l10*0.25,39:r16_l10*0.25;tutti_l1_mezzo=32:r16_l1*0.5,34:r16_l1*0.5,35:r16_l1*0.5,36:r16_l1*0.5,37:r16_l1*0.5,38:r16_l1*0.5,39:r16_l1*0.5;ultimi3_mezzo=37:r16_l10*0.5,38:r16_l10*0.5,39:r16_l10*0.5;ultimi2_r32l1=38:r32_l1,39:r32_l1;ultimi2_r32l1_mezzo=38:r32_l1*0.5,39:r32_l1*0.5;ultimi3_l1=37:r16_l1,38:r16_l1,39:r16_l1;L39x05=39:r16_l10*0.5"
