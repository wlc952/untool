#!/bin/bash

export TPUKERNEL_TOP=$(cd $(dirname "${BASH_SOURCE[0]}")/.. && pwd)
echo "export TPUKERNEL_TOP=${TPUKERNEL_TOP}"
source ${TPUKERNEL_TOP}/scripts/version_info.sh
source ${TPUKERNEL_TOP}/scripts/prepare_toolchains.sh

function use_cmodel(){
  echo "CMODEL mode"
  export TPUKERNEL_DEV_MODE="cmodel"
  export BMLIB_CMODEL_PATH=$TPUKERNEL_TOP/lib/libcmodel_firmware.so
  export PS1="(${TPUKERNEL_DEV_MODE})\\w\$ "
  pushd $TPUKERNEL_TOP/lib/ >/dev/null && {
      ln -sf libbmlib_cmodel.so libbmlib.so
      ln -sf libbmlib_cmodel.so libbmlib.so.0
      popd > /dev/null
  }
  if [ -n "$TPUKERNEL_FIRMWARE_PATH_BACKUP" ]; then
    export TPUKERNEL_FIRMWARE_PATH=$TPUKERNEL_FIRMWARE_PATH_BACKUP
    unset TPUKERNEL_FIRMWARE_PATH_BACKUP
  fi
}

function use_pcie(){
  if [ "${FIRMWARE_CHIPID}" == "tpulv6" ] || [ "${FIRMWARE_CHIPID}" == "tpulv8" ]; then
    echo "${FIRMWARE_CHIPID} cannot be used on PCIE mode"
    return
  fi
  echo "DEVICE PCIE mode"
  if [ -n "$TPUKERNEL_FIRMWARE_PATH" ]; then
    export TPUKERNEL_FIRMWARE_PATH_BACKUP=$TPUKERNEL_FIRMWARE_PATH
  fi
  unset BMLIB_CMODEL_PATH
  unset TPUKERNEL_FIRMWARE_PATH
  export TPUKERNEL_DEV_MODE="pcie"
  export PS1="(${TPUKERNEL_DEV_MODE})\\w\$ "
  rm -f $TPUKERNEL_TOP/lib/libbmlib.so
}

function use_soc(){
  echo "DEVICE SOC mode"
  if [ -n "$TPUKERNEL_FIRMWARE_PATH" ]; then
    export TPUKERNEL_FIRMWARE_PATH_BACKUP=$TPUKERNEL_FIRMWARE_PATH
  fi
  unset TPUKERNEL_FIRMWARE_PATH
  unset BMLIB_CMODEL_PATH
  export TPUKERNEL_DEV_MODE="soc"
  export PS1="(${TPUKERNEL_DEV_MODE})\\w\$ "
  rm -f $TPUKERNEL_TOP/lib/libbmlib.so
}

function set_cmodel_firmware {
     export TPUKERNEL_FIRMWARE_PATH=`realpath $1`
}

use_cmodel
