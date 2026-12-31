//! H.264's parameter sets, as Vulkan has them.

use ash::vk;
use ash::vk::native as std_video;

use h26x::gpu::fixed::{H264Picture, H264Reference};
use h26x::h264::{Pps, ScalingLists, Sps};

/// Vulkan's number for a level: its place in the list of them.
fn level(idc: u8) -> std_video::StdVideoH264LevelIdc {
    const LEVELS: [u8; 19] = [
        10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62,
    ];
    let place = LEVELS.iter().position(|&l| l >= idc);
    place.unwrap_or(LEVELS.len() - 1) as _
}

/// The profile that a card is asked for, if it is one that Vulkan has.
pub fn profile(sps: &Sps) -> Option<u32> {
    match sps.profile_idc {
        // Constrained Baseline is a part of Main.
        66 if sps.constraint_flags & 0x40 != 0 => Some(77),
        66 | 77 | 100 => Some(u32::from(sps.profile_idc)),
        _ => None,
    }
}

/// What the parameter sets point to, and must stay while they are read.
pub struct Sets {
    offsets: Vec<i32>,
    lists: Option<Box<std_video::StdVideoH264ScalingLists>>,
}

impl Sets {
    pub fn new(sps: &Sps, scaling: Option<&ScalingLists>) -> Self {
        let lists = scaling.map(|s| {
            let (four, eight) = s.coded();
            Box::new(std_video::StdVideoH264ScalingLists {
                scaling_list_present_mask: 0xFFF,
                use_default_scaling_matrix_mask: 0,
                ScalingList4x4: four,
                ScalingList8x8: eight,
            })
        });
        Self {
            offsets: sps.offset_for_ref_frame.clone(),
            lists,
        }
    }

    pub fn sps(&self, s: &Sps) -> std_video::StdVideoH264SequenceParameterSet {
        // SAFETY: plain numbers and pointers, for which zero is a value.
        let mut out: std_video::StdVideoH264SequenceParameterSet = unsafe { std::mem::zeroed() };
        let f = &mut out.flags;
        let given = |bit: u8| u32::from(s.constraint_flags >> (7 - bit) & 1);
        f.set_constraint_set0_flag(given(0));
        f.set_constraint_set1_flag(given(1));
        f.set_constraint_set2_flag(given(2));
        f.set_constraint_set3_flag(given(3));
        f.set_constraint_set4_flag(given(4));
        f.set_constraint_set5_flag(given(5));
        f.set_direct_8x8_inference_flag(s.direct_8x8_inference.into());
        f.set_mb_adaptive_frame_field_flag(s.mb_adaptive_frame_field.into());
        f.set_frame_mbs_only_flag(s.frame_mbs_only.into());
        f.set_delta_pic_order_always_zero_flag(s.delta_pic_order_always_zero.into());
        f.set_gaps_in_frame_num_value_allowed_flag(s.gaps_in_frame_num_allowed.into());
        f.set_qpprime_y_zero_transform_bypass_flag(s.transform_bypass.into());
        out.profile_idc = profile(s).unwrap_or(100) as _;
        out.level_idc = level(s.level_idc);
        out.chroma_format_idc = s.chroma_format_idc as _;
        out.seq_parameter_set_id = s.id as u8;
        out.bit_depth_luma_minus8 = (s.bit_depth_luma - 8) as u8;
        out.bit_depth_chroma_minus8 = (s.chroma_bit_depth() - 8) as u8;
        out.log2_max_frame_num_minus4 = (s.log2_max_frame_num - 4) as u8;
        out.pic_order_cnt_type = s.poc_type as _;
        out.offset_for_non_ref_pic = s.offset_for_non_ref_pic;
        out.offset_for_top_to_bottom_field = s.offset_for_top_to_bottom_field;
        out.log2_max_pic_order_cnt_lsb_minus4 = s.log2_max_poc_lsb.saturating_sub(4) as u8;
        out.num_ref_frames_in_pic_order_cnt_cycle = self.offsets.len() as u8;
        out.max_num_ref_frames = s.max_num_ref_frames as u8;
        out.pic_width_in_mbs_minus1 = s.pic_width_in_mbs - 1;
        out.pic_height_in_map_units_minus1 = s.pic_height_in_map_units - 1;
        if !self.offsets.is_empty() {
            out.pOffsetForRefFrame = self.offsets.as_ptr();
        }
        out
    }

    pub fn pps(&self, p: &Pps) -> std_video::StdVideoH264PictureParameterSet {
        // SAFETY: as above.
        let mut out: std_video::StdVideoH264PictureParameterSet = unsafe { std::mem::zeroed() };
        let f = &mut out.flags;
        f.set_transform_8x8_mode_flag(p.transform_8x8_mode.into());
        f.set_redundant_pic_cnt_present_flag(p.redundant_pic_cnt_present.into());
        f.set_constrained_intra_pred_flag(p.constrained_intra_pred.into());
        f.set_deblocking_filter_control_present_flag(p.deblocking_filter_control_present.into());
        f.set_weighted_pred_flag(p.weighted_pred.into());
        f.set_bottom_field_pic_order_in_frame_present_flag(
            p.bottom_field_pic_order_in_frame_present.into(),
        );
        f.set_entropy_coding_mode_flag(p.cabac.into());
        f.set_pic_scaling_matrix_present_flag(self.lists.is_some().into());
        out.seq_parameter_set_id = p.sps_id as u8;
        out.pic_parameter_set_id = p.id as u8;
        out.num_ref_idx_l0_default_active_minus1 = (p.num_ref_idx_l0_default - 1) as u8;
        out.num_ref_idx_l1_default_active_minus1 = (p.num_ref_idx_l1_default - 1) as u8;
        out.weighted_bipred_idc = p.weighted_bipred_idc as _;
        out.pic_init_qp_minus26 = (p.pic_init_qp - 26) as i8;
        out.pic_init_qs_minus26 = (p.pic_init_qs - 26) as i8;
        out.chroma_qp_index_offset = p.chroma_qp_index_offset as i8;
        out.second_chroma_qp_index_offset = p.second_chroma_qp_index_offset as i8;
        if let Some(lists) = &self.lists {
            out.pScalingLists = &raw const **lists;
        }
        out
    }
}

pub fn picture(p: &H264Picture<'_>) -> std_video::StdVideoDecodeH264PictureInfo {
    // SAFETY: as above.
    let mut out: std_video::StdVideoDecodeH264PictureInfo = unsafe { std::mem::zeroed() };
    out.flags.set_is_intra(p.intra.into());
    out.flags.set_IdrPicFlag(p.header.is_idr().into());
    out.flags.set_is_reference(p.header.is_reference().into());
    out.seq_parameter_set_id = p.sps.id as u8;
    out.pic_parameter_set_id = p.pps.id as u8;
    out.frame_num = p.header.frame_num as u16;
    out.idr_pic_id = p.header.idr_pic_id as u16;
    out.PicOrderCnt = p.poc;
    out
}

pub fn reference(r: &H264Reference) -> std_video::StdVideoDecodeH264ReferenceInfo {
    // SAFETY: as above.
    let mut out: std_video::StdVideoDecodeH264ReferenceInfo = unsafe { std::mem::zeroed() };
    out.flags
        .set_used_for_long_term_reference(r.long_term.into());
    out.FrameNum = r.frame_num as u16;
    out.PicOrderCnt = r.poc;
    out
}

/// Vulkan's name for the codec.
pub const OPERATION: vk::VideoCodecOperationFlagsKHR = vk::VideoCodecOperationFlagsKHR::DECODE_H264;
