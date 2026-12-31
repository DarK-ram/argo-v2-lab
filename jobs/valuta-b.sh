#!/bin/bash
# Rango, peso del testo normale e scala, sui due ultimi strati
source tools/setup.sh std base swift
tools/valuta_job.sh "L39r8=39:r8_l10;L39r32=39:r32_l10;L39l1=39:r16_l1;L39l100=39:r16_l100;L39r32l1=39:r32_l1;L39x2=39:r16_l10*2;L38l1=38:r16_l1;L38l100=38:r16_l100;L38r32l1=38:r32_l1"
