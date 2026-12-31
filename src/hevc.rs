//! HEVC's parameter sets, as Vulkan has them.

use ash::vk;
use ash::vk::native as std_video;

use h26x::gpu::fixed::HevcPicture;
use h26x::hevc::{Pps, ScalingList, Sps, StRps};

/// Vulkan's number for a level: its place in the list of them.
fn level(idc: u8) -> std_video::StdVideoH265LevelIdc {
    const LEVELS: [u8; 13] = [30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186];
    let place = LEVELS.iter().position(|&l| l >= idc);
    place.unwrap_or(LEVELS.len() - 1) as _
}

/// The profile that a card is asked for: Main or Main 10, by the samples.
pub fn profile(sps: &Sps) -> Option<u32> {
    match sps.bit_depth_luma {
        _ if sps.range_ext.is_some() || sps.scc.is_some() => None,
        8 => Some(1),
        10 => Some(2),
        _ => None,
    }
}

pub fn short_term(set: &StRps) -> std_video::StdVideoH265ShortTermRefPicSet {
    // SAFETY: plain numbers, for which zero is a value.
    let mut out: std_video::StdVideoH265ShortTermRefPicSet = unsafe { std::mem::zeroed() };
    let fill = |from: &[(i32, bool)], steps: &mut [u16; 16], used: &mut u16| {
        let mut before = 0;
        for (i, &(poc, is_used)) in from.iter().take(16).enumerate() {
            steps[i] = (poc.abs_diff(before) - 1) as u16;
            *used |= u16::from(is_used) << i;
            before = poc;
        }
        from.len() as u8
    };
    out.num_negative_pics = fill(
        &set.neg,
        &mut out.delta_poc_s0_minus1,
        &mut out.used_by_curr_pic_s0_flag,
    );
    out.num_positive_pics = fill(
        &set.pos,
        &mut out.delta_poc_s1_minus1,
        &mut out.used_by_curr_pic_s1_flag,
    );
    out
}

/// What the parameter sets point to, and must stay while they are read.
pub struct Sets {
    level: Box<std_video::StdVideoH265ProfileTierLevel>,
    buffers: Box<std_video::StdVideoH265DecPicBufMgr>,
    short: Vec<std_video::StdVideoH265ShortTermRefPicSet>,
    long: Box<std_video::StdVideoH265LongTermRefPicsSps>,
    lists: Option<Box<std_video::StdVideoH265ScalingLists>>,
}

impl Sets {
    pub fn new(s: &Sps, scaling: Option<&ScalingList>) -> Self {
        // SAFETY: as above, for the three.
        let mut tier: std_video::StdVideoH265ProfileTierLevel = unsafe { std::mem::zeroed() };
        tier.flags.set_general_tier_flag(s.ptl.tier.into());
        tier.flags.set_general_progressive_source_flag(1);
        tier.general_profile_idc = profile(s).unwrap_or(1) as _;
        tier.general_level_idc = level(s.ptl.level_idc);
        let buffers = std_video::StdVideoH265DecPicBufMgr {
            max_latency_increase_plus1: [s.max_latency_increase_plus1; 7],
            max_dec_pic_buffering_minus1: [(s.max_dec_pic_buffering.max(1) - 1) as u8; 7],
            max_num_reorder_pics: [s.max_num_reorder_pics as u8; 7],
        };
        let mut long = std_video::StdVideoH265LongTermRefPicsSps {
            used_by_curr_pic_lt_sps_flag: 0,
            lt_ref_pic_poc_lsb_sps: [0; 32],
        };
        for (i, &(lsb, used)) in s.lt_ref_pics.iter().take(32).enumerate() {
            long.lt_ref_pic_poc_lsb_sps[i] = lsb;
            long.used_by_curr_pic_lt_sps_flag |= u32::from(used) << i;
        }
        let lists = scaling.map(|l| {
            Box::new(std_video::StdVideoH265ScalingLists {
                ScalingList4x4: std::array::from_fn(|m| {
                    let list = l.coded(0, m);
                    std::array::from_fn(|i| list[i])
                }),
                ScalingList8x8: std::array::from_fn(|m| l.coded(1, m)),
                ScalingList16x16: std::array::from_fn(|m| l.coded(2, m)),
                ScalingList32x32: std::array::from_fn(|m| l.coded(3, 3 * m)),
                ScalingListDCCoef16x16: l.dc[0],
                ScalingListDCCoef32x32: [l.dc[1][0], l.dc[1][3]],
            })
        });
        Self {
            level: Box::new(tier),
            buffers: Box::new(buffers),
            short: s.st_rps.iter().map(short_term).collect(),
            long: Box::new(long),
            lists,
        }
    }

    pub fn vps(&self, s: &Sps) -> std_video::StdVideoH265VideoParameterSet {
        // SAFETY: plain numbers and pointers, for which zero is a value.
        let mut out: std_video::StdVideoH265VideoParameterSet = unsafe { std::mem::zeroed() };
        out.vps_video_parameter_set_id = s.vps_id as u8;
        out.vps_max_sub_layers_minus1 = (s.max_sub_layers.max(1) - 1) as u8;
        out.pDecPicBufMgr = &raw const *self.buffers;
        out.pProfileTierLevel = &raw const *self.level;
        out
    }

    pub fn sps(&self, s: &Sps) -> std_video::StdVideoH265SequenceParameterSet {
        // SAFETY: as above.
        let mut out: std_video::StdVideoH265SequenceParameterSet = unsafe { std::mem::zeroed() };
        let f = &mut out.flags;
        f.set_scaling_list_enabled_flag(s.scaling_list_enabled.into());
        f.set_sps_scaling_list_data_present_flag(self.lists.is_some().into());
        f.set_amp_enabled_flag(s.amp_enabled.into());
        f.set_sample_adaptive_offset_enabled_flag(s.sao_enabled.into());
        f.set_pcm_enabled_flag(s.pcm_enabled.into());
        f.set_long_term_ref_pics_present_flag(s.long_term_ref_pics_present.into());
        f.set_sps_temporal_mvp_enabled_flag(s.temporal_mvp_enabled.into());
        f.set_strong_intra_smoothing_enabled_flag(s.strong_intra_smoothing.into());
        out.chroma_format_idc = s.chroma_format_idc as _;
        out.pic_width_in_luma_samples = s.width;
        out.pic_height_in_luma_samples = s.height;
        out.sps_video_parameter_set_id = s.vps_id as u8;
        out.sps_max_sub_layers_minus1 = (s.max_sub_layers.max(1) - 1) as u8;
        out.sps_seq_parameter_set_id = s.id as u8;
        out.bit_depth_luma_minus8 = (s.bit_depth_luma - 8) as u8;
        out.bit_depth_chroma_minus8 = (s.bit_depth_chroma - 8) as u8;
        out.log2_max_pic_order_cnt_lsb_minus4 = (s.log2_max_poc_lsb - 4) as u8;
        out.log2_min_luma_coding_block_size_minus3 = (s.log2_min_cb_size - 3) as u8;
        out.log2_diff_max_min_luma_coding_block_size = (s.log2_ctb_size - s.log2_min_cb_size) as u8;
        out.log2_min_luma_transform_block_size_minus2 = (s.log2_min_tb_size - 2) as u8;
        out.log2_diff_max_min_luma_transform_block_size =
            (s.log2_max_tb_size - s.log2_min_tb_size) as u8;
        out.max_transform_hierarchy_depth_inter = s.max_th_depth_inter as u8;
        out.max_transform_hierarchy_depth_intra = s.max_th_depth_intra as u8;
        out.num_short_term_ref_pic_sets = self.short.len() as u8;
        out.num_long_term_ref_pics_sps = s.lt_ref_pics.len() as u8;
        if s.pcm_enabled {
            let (luma, chroma, min, max, unfiltered) = s.pcm;
            out.flags
                .set_pcm_loop_filter_disabled_flag(unfiltered.into());
            out.pcm_sample_bit_depth_luma_minus1 = (luma - 1) as u8;
            out.pcm_sample_bit_depth_chroma_minus1 = (chroma - 1) as u8;
            out.log2_min_pcm_luma_coding_block_size_minus3 = (min - 3) as u8;
            out.log2_diff_max_min_pcm_luma_coding_block_size = (max - min) as u8;
        }
        out.pProfileTierLevel = &raw const *self.level;
        out.pDecPicBufMgr = &raw const *self.buffers;
        // Null if there are none: a driver copies what is there without counting.
        if !self.short.is_empty() {
            out.pShortTermRefPicSet = self.short.as_ptr();
        }
        if !s.lt_ref_pics.is_empty() {
            out.pLongTermRefPicsSps = &raw const *self.long;
        }
        if let Some(lists) = &self.lists {
            out.pScalingLists = &raw const **lists;
        }
        out
    }

    pub fn pps(&self, p: &Pps, vps: u32) -> std_video::StdVideoH265PictureParameterSet {
        // SAFETY: as above.
        let mut out: std_video::StdVideoH265PictureParameterSet = unsafe { std::mem::zeroed() };
        let filter = p.deblocking_override_enabled
            || p.deblocking_disabled
            || p.beta_offset != 0
            || p.tc_offset != 0;
        let f = &mut out.flags;
        f.set_dependent_slice_segments_enabled_flag(p.dependent_slice_segments_enabled.into());
        f.set_output_flag_present_flag(p.output_flag_present.into());
        f.set_sign_data_hiding_enabled_flag(p.sign_data_hiding.into());
        f.set_cabac_init_present_flag(p.cabac_init_present.into());
        f.set_constrained_intra_pred_flag(p.constrained_intra_pred.into());
        f.set_transform_skip_enabled_flag(p.transform_skip_enabled.into());
        f.set_cu_qp_delta_enabled_flag(p.cu_qp_delta_enabled.into());
        f.set_pps_slice_chroma_qp_offsets_present_flag(p.slice_chroma_qp_offsets_present.into());
        f.set_weighted_pred_flag(p.weighted_pred.into());
        f.set_weighted_bipred_flag(p.weighted_bipred.into());
        f.set_transquant_bypass_enabled_flag(p.transquant_bypass_enabled.into());
        f.set_tiles_enabled_flag(p.tiles_enabled.into());
        f.set_entropy_coding_sync_enabled_flag(p.entropy_coding_sync.into());
        f.set_uniform_spacing_flag(p.tiles_raw.2.into());
        f.set_loop_filter_across_tiles_enabled_flag(p.loop_filter_across_tiles.into());
        f.set_pps_loop_filter_across_slices_enabled_flag(p.loop_filter_across_slices.into());
        f.set_deblocking_filter_control_present_flag(filter.into());
        f.set_deblocking_filter_override_enabled_flag(p.deblocking_override_enabled.into());
        f.set_pps_deblocking_filter_disabled_flag(p.deblocking_disabled.into());
        f.set_pps_scaling_list_data_present_flag(self.lists.is_some().into());
        f.set_lists_modification_present_flag(p.lists_modification_present.into());
        f.set_slice_segment_header_extension_present_flag(p.slice_header_extension_present.into());
        out.pps_pic_parameter_set_id = p.id as u8;
        out.pps_seq_parameter_set_id = p.sps_id as u8;
        out.sps_video_parameter_set_id = vps as u8;
        out.num_extra_slice_header_bits = p.num_extra_slice_header_bits as u8;
        out.num_ref_idx_l0_default_active_minus1 = (p.num_ref_idx_l0_default - 1) as u8;
        out.num_ref_idx_l1_default_active_minus1 = (p.num_ref_idx_l1_default - 1) as u8;
        out.init_qp_minus26 = (p.init_qp - 26) as i8;
        out.diff_cu_qp_delta_depth = p.diff_cu_qp_delta_depth as u8;
        out.pps_cb_qp_offset = p.cb_qp_offset as i8;
        out.pps_cr_qp_offset = p.cr_qp_offset as i8;
        out.pps_beta_offset_div2 = (p.beta_offset / 2) as i8;
        out.pps_tc_offset_div2 = (p.tc_offset / 2) as i8;
        out.log2_parallel_merge_level_minus2 = (p.log2_parallel_merge_level - 2) as u8;
        if p.tiles_enabled {
            out.num_tile_columns_minus1 = p.col_bd.len().saturating_sub(2) as u8;
            out.num_tile_rows_minus1 = p.row_bd.len().saturating_sub(2) as u8;
            for (to, w) in out.column_width_minus1.iter_mut().zip(p.col_bd.windows(2)) {
                *to = (w[1] - w[0] - 1) as u16;
            }
            for (to, w) in out.row_height_minus1.iter_mut().zip(p.row_bd.windows(2)) {
                *to = (w[1] - w[0] - 1) as u16;
            }
        }
        if let Some(lists) = &self.lists {
            out.pScalingLists = &raw const **lists;
        }
        out
    }
}

/// `slot` finds where the card has a picture.
pub fn picture(
    p: &HevcPicture<'_>,
    slot: impl Fn(u64) -> Option<u8>,
) -> std_video::StdVideoDecodeH265PictureInfo {
    const NONE: u8 = 0xFF;
    // SAFETY: as above.
    let mut out: std_video::StdVideoDecodeH265PictureInfo = unsafe { std::mem::zeroed() };
    out.flags.set_IrapPicFlag(p.irap.into());
    out.flags.set_IdrPicFlag(p.idr.into());
    out.flags.set_IsReference(p.reference.into());
    out.flags
        .set_short_term_ref_pic_set_sps_flag((p.set_bits == 0 && !p.idr).into());
    out.sps_video_parameter_set_id = p.sps.vps_id as u8;
    out.pps_seq_parameter_set_id = p.sps.id as u8;
    out.pps_pic_parameter_set_id = p.pps.id as u8;
    out.NumDeltaPocsOfRefRpsIdx = p.set_from as u8;
    out.PicOrderCntVal = p.poc;
    out.NumBitsForSTRefPicSetInSlice = p.set_bits as u16;
    let slots = |ids: &[u64]| -> [u8; 8] {
        std::array::from_fn(|i| ids.get(i).and_then(|&id| slot(id)).unwrap_or(NONE))
    };
    out.RefPicSetStCurrBefore = slots(p.sets[0]);
    out.RefPicSetStCurrAfter = slots(p.sets[1]);
    out.RefPicSetLtCurr = slots(p.sets[2]);
    out
}

pub fn reference(poc: i32, long_term: bool) -> std_video::StdVideoDecodeH265ReferenceInfo {
    // SAFETY: as above.
    let mut out: std_video::StdVideoDecodeH265ReferenceInfo = unsafe { std::mem::zeroed() };
    out.flags.set_used_for_long_term_reference(long_term.into());
    out.PicOrderCntVal = poc;
    out
}

/// Vulkan's name for the codec.
pub const OPERATION: vk::VideoCodecOperationFlagsKHR = vk::VideoCodecOperationFlagsKHR::DECODE_H265;
