#!/bin/bash

host_toolchain=$1
CURRENT_DIR=$(cd $(dirname "${BASH_SOURCE[0]}") && pwd)
if [ -z "$CROSS_TOOLCHAINS" ]; then
  echo "============================${CURRENT_DIR}==========================="
  export CROSS_TOOLCHAINS=$TPUKERNEL_TOP/../host-tools/gcc/
fi
# Prepare SOC host toolchain, support aarch64-none-linux-gnu- or aarch64-linux-gnu-
# For cv184x support arm-none-linux-musleabihf-
if [ "${FIRMWARE_CHIPID}" == "tpulv8" ];then
  export SOC_HOST_TOOLCHAIN_PREFIX=$CROSS_TOOLCHAINS/arm-gnu-toolchain-11.3.rel1-x86_64-arm-none-linux-musleabihf/bin/arm-none-linux-musleabihf-
else
  export SOC_HOST_TOOLCHAIN_PREFIX=aarch64-none-linux-gnu-
fi

gcc_path=`which ${SOC_HOST_TOOLCHAIN_PREFIX}gcc`

if [ "${FIRMWARE_CHIPID}" != "tpulv8" ]; then
  if [ -z "$gcc_path" ]; then
      echo "Cannot find ${SOC_HOST_TOOLCHAIN_PREFIX}gcc, try aarch64-linux-gnu-gcc"
      export SOC_HOST_TOOLCHAIN_PREFIX=aarch64-linux-gnu-
      gcc_path=`which ${SOC_HOST_TOOLCHAIN_PREFIX}gcc`
  fi
  if [ -z "$gcc_path" ]; then
      echo "Cannot find ${SOC_HOST_TOOLCHAIN_PREFIX}gcc, please install aarch64 compilers"
  else
      $gcc_path -v 2>&1 | grep "gcc version"
  fi
fi

# Prepare device toolchain,
# for bm1684x, support aarch64-none-linux-gnu- or aarch64-linux-gnu-
# for tpulv6, support Xuantie compilers
# for tpulv8,support arm-none-linux-musleabihf-
export DEVICE_TOOLCHAIN_PREFIX=$SOC_HOST_TOOLCHAIN_PREFIX
if [ "${FIRMWARE_CHIPID}" == "tpulv6" ]; then
  mkdir -p $CROSS_TOOLCHAINS
  pushd $CROSS_TOOLCHAINS >>/dev/null
  riscv_toolchain="Xuantie-900-gcc-linux-5.10.4-glibc-x86_64-V2.6.1"
  riscv_file=${riscv_toolchain}-20220906
  if [ ! -d "${riscv_toolchain}" ]; then
      if [ ! -e "${riscv_toolchain}.tar.xz" ]; then
          wget https://occ-oss-prod.oss-cn-hangzhou.aliyuncs.com/resource//1695015316167/${riscv_file}.tar.gz
      fi
      tar xzvf "${riscv_file}.tar.gz"
  fi
  export DEVICE_TOOLCHAIN_PREFIX=$CROSS_TOOLCHAINS/${riscv_toolchain}/bin/riscv64-unknown-linux-gnu-
  popd >>/dev/null
fi

# PCIE mode
if [ "${host_toolchain}" == "loongarch64" ]; then
  mkdir -p $CROSS_TOOLCHAINS
  pushd $CROSS_TOOLCHAINS >>/dev/null
  loongarch64_toolchain="loongson-gnu-toolchain-8.3-x86_64-loongarch64-linux-gnu-rc1.1"
  if [ ! -d "${loongarch64_toolchain}" ]; then
    if [ ! -e "${loongarch64_toolchain}.tar.xz" ]; then
        wget http://ftp.loongnix.cn/toolchain/gcc/release/loongarch/gcc8/${loongarch64_toolchain}.tar.xz
    fi
    tar xvf "${loongarch64_toolchain}.tar.xz"
  fi
  popd >>/dev/null
fi

echo "export CROSS_TOOLCHAINS=$CROSS_TOOLCHAINS"
echo "export SOC_HOST_TOOLCHAIN_PREFIX=$SOC_HOST_TOOLCHAIN_PREFIX"
echo "export DEVICE_TOOLCHAIN_PREFIX=$DEVICE_TOOLCHAIN_PREFIX"
