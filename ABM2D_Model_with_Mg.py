import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
import os
import warnings

warnings.filterwarnings('ignore')

# FFMpeg setup (after pip install imageio[ffmpeg])
try:
    import imageio

    ffmpeg_path = imageio.plugins.ffmpeg.get_exe()
    matplotlib.rcParams['animation.ffmpeg_path'] = ffmpeg_path
    print(f"FFMpeg found: {ffmpeg_path}")
except Exception as e:
    print(f"FFMpeg not found: {e}")
    print("Will save images instead of videos.")

# Output directory
output_dir = r"C:\Users\kaana\OneDrive\Masaüstü\ABM_2D_Model_Files_Figures"
os.makedirs(output_dir, exist_ok=True)

print(f"Results will be saved to: {output_dir}")

def mg_modulation(Mg, f_min, f_max, K, n, K_tox, m):
    """İki fazlı (biphasic) magnezyum modülasyon faktörü."""
    rising = Mg**n / (K**n + Mg**n)
    falling = K_tox**m / (K_tox**m + Mg**m)
    return f_min + (f_max - f_min) * rising * falling

def ABM_2D_Model(Mg=0.8, M=5, make_videos=True):
    """
    Computes multiple realizations of Pillay_2017_CA
    """
    # ========================================================================
    # Name Solution Files
    # ========================================================================
    filename = '9jul2020_PillayCAModel_Fixed_P_p5e-2_P_m1_k100'

    # ========================================================================
    # MAGNEZYUM AYARLARI
    # ========================================================================
    # Taranacak magnezyum konsantrasyonu (mM). Fizyolojik referans = 0.8 mM.
    # Fizyolojik referans = 0.8 mM.

    # mg_kalibrasyon.py'den gelen kalibre parametreler (Wang ve ark. 2025)
    mg_params = dict(f_min=1.000, f_max=2.367, K=5.013,
                     n=4.847, K_tox=9.686, m=11.945)

    # Bu konsantrasyonda modülasyon faktörü
    f = mg_modulation(Mg, **mg_params)
    print(f"\n[Mg] = {Mg} mM  ->  modülasyon faktörü f = {f:.4f}")

    # ========================================================================
    # Parameter values
    # ========================================================================
    # Baz (fizyolojik, magnezyumsuz) değerler
    P_m_0 = 1.0  # Movement
    P_p_0 = 5e-2  # Branching
    k_0 = 100  # TAF sensitivity

    Parameters = {}
    Parameters['N'] = 200 + 1  # Number of Lattice points
    Parameters['h'] = 1.0 / (Parameters['N'] - 1)  # Spatial step size
    Parameters['Q'] = 2 * Parameters['N'] + 50  # Number of cells to track
    Parameters['dt'] = 1.0 / 160  # Time Step
    Parameters['Tf'] = 2.0  # Final Time

    # --- Magnezyumla ölçeklenen parametreler ---
    # P_m bir olasılık olduğu için 1.0'ı geçemez -> min ile sınırlanır
    Parameters['P_m'] = min(1.0, P_m_0 * f)  # Probability of Movement
    Parameters['P_p'] = P_p_0 * f  # Probability of branching
    Parameters['k'] = k_0 * f  # TAF sensitivity

    print(f"  P_m = {Parameters['P_m']:.4f}  (baz {P_m_0})")
    print(f"  P_p = {Parameters['P_p']:.4f}  (baz {P_p_0})")
    print(f"  k   = {Parameters['k']:.4f}  (baz {k_0})")

    Parameters['a_n'] = True  # Tip-to-Tip Anastomosis
    Parameters['a_e'] = True  # Tip-to-Sprout Anastomosis
    Parameters['EC_Branching_YesNo'] = False  # Add stalk cell after branching

    Parameters['M'] = M  # Number of Realizations
    Parameters['Mg'] = Mg  # magnezyum değerini de saklayalım
    filename = filename + f'_Mg{Mg}mM_' + str(Parameters['M']) + 'Realizations'

    # PREPEND OUTPUT DIRECTORY TO FILENAME
    filename = os.path.join(output_dir, filename)

    # ========================================================================
    # TAF Concentration: c(x,y) = x
    # ========================================================================
    N = Parameters['N']
    x_vals = np.linspace(0, 1, N)
    y_vals = np.linspace(0, 1, N)
    c = np.tile(x_vals, (N, 1))  # c(x,y) = x

    # Graph c(x,y)
    fig_surf = plt.figure()
    ax_surf = fig_surf.add_subplot(111, projection='3d')
    X_mesh, Y_mesh = np.meshgrid(x_vals, y_vals)
    ax_surf.plot_surface(X_mesh, Y_mesh, c, cmap='viridis')
    ax_surf.set_xlabel('x')
    ax_surf.set_ylabel('y')
    ax_surf.set_zlabel('c(x,y)')
    plt.title('TAF Concentration')
    plt.savefig(filename + '_TAF_Concentration.png')
    plt.close()
    print(f"Saved: {filename}_TAF_Concentration.png")

    # ========================================================================
    # Pre-allocate solutions
    # ========================================================================
    Time = np.arange(0, Parameters['Tf'] + Parameters['dt'] / 2, Parameters['dt'])
    Lt = len(Time)

    TC_ColumnAverages = np.zeros((N, Lt, Parameters['M']))
    EC_ColumnAverages = np.zeros((N, Lt, Parameters['M']))
    Perfused_ColumnAverages = np.zeros((N, Lt, Parameters['M']))
    NumberSelfLoops = np.zeros((Lt, Parameters['M']), dtype=np.uint16)
    NumberTipTipAnastomoses = np.zeros((Lt, Parameters['M']), dtype=np.uint16)
    NumberTipSproutAnastomoses = np.zeros((Lt, Parameters['M']), dtype=np.uint16)
    NumberofTipCellsTime = np.zeros((Lt, Parameters['M']), dtype=np.uint16)
    NumberofBranchEvents = np.zeros((Lt, Parameters['M']), dtype=np.uint16)
    NumberBacktrackingLoops = np.zeros((Lt, Parameters['M']), dtype=np.uint16)

    SproutLengths = np.zeros((Parameters['Q'], Lt, Parameters['M']), dtype=np.uint16)
    BranchLengths = np.zeros((Parameters['Q'], Lt, Parameters['M']), dtype=np.uint16)
    NumberofLargeSelfLoops = np.zeros(Parameters['M'], dtype=np.uint16)

    SurvivingSprouts_LateralMovement = []
    SurvivingSprouts_LengthofSprout = []
    SurvivingSprouts_RatioofLateralMovement = []

    SproutsAliveYesNo = np.zeros(Parameters['M'], dtype=bool)
    ReachedTumorYesNo = np.zeros(Parameters['M'], dtype=bool)
    Average2DTipCellNetwork = np.zeros((N, N, Lt))
    Average2DStalkCellNetwork = np.zeros((N, N, Lt))

    Num_realizations = Parameters['M']

    # ========================================================================
    # Solve the ABM for M realizations
    # ========================================================================
    for R in range(Parameters['M']):
        print(f'Solving for Realization {R + 1}')
        result = Pillay_2017_CA(c, Parameters)

        (_, _, tc_col_avg, ec_col_avg, example_networks,
         num_self_loops, num_tip_tip, num_tip_sprout,
         num_tip_cells, num_branch_events, sprout_lengths,
         num_backtracking, branch_lengths, num_large_self_loops,
         example_perfused, perfused_col_avg, _,
         example_tc_solution, example_ec_solution, _, _, _,
         sprouts_alive, reached_tumor) = result

        TC_ColumnAverages[:, :, R] = tc_col_avg
        EC_ColumnAverages[:, :, R] = ec_col_avg
        Perfused_ColumnAverages[:, :, R] = perfused_col_avg

        NumberSelfLoops[:, R] = num_self_loops
        NumberTipTipAnastomoses[:, R] = num_tip_tip
        NumberTipSproutAnastomoses[:, R] = num_tip_sprout
        NumberofTipCellsTime[:, R] = num_tip_cells
        NumberofBranchEvents[:, R] = num_branch_events
        NumberBacktrackingLoops[:, R] = num_backtracking

        # Ensure shapes match for sprout/branch lengths
        sl_rows = min(sprout_lengths.shape[0], Parameters['Q'])
        sl_cols = min(sprout_lengths.shape[1], Lt)
        SproutLengths[:sl_rows, :sl_cols, R] = sprout_lengths[:sl_rows, :sl_cols]

        bl_rows = min(branch_lengths.shape[0], Parameters['Q'])
        bl_cols = min(branch_lengths.shape[1], Lt)
        BranchLengths[:bl_rows, :bl_cols, R] = branch_lengths[:bl_rows, :bl_cols]

        NumberofLargeSelfLoops[R] = num_large_self_loops
        SproutsAliveYesNo[R] = sprouts_alive
        ReachedTumorYesNo[R] = reached_tumor

        Average2DTipCellNetwork += example_tc_solution.astype(np.float64)
        Average2DStalkCellNetwork += example_ec_solution.astype(np.float64)

    Networks = example_networks
    PerfusedNetworks = example_perfused
    TC_Solution = example_tc_solution
    EC_Solution = example_ec_solution

    # ========================================================================
    # Take averages
    # ========================================================================
    Average2DTipCellNetwork = Average2DTipCellNetwork / Parameters['M']
    Average2DStalkCellNetwork = Average2DStalkCellNetwork / Parameters['M']
    TC_ColumnAverage = np.mean(TC_ColumnAverages, axis=2)
    EC_ColumnAverage = np.mean(EC_ColumnAverages, axis=2)
    Perfused_ColumnAverage = np.mean(Perfused_ColumnAverages, axis=2)

    TotalLoopsFormedNoSelfLoops = np.sum(
        NumberTipTipAnastomoses.astype(np.float64) + NumberTipSproutAnastomoses.astype(np.float64),
        axis=0
    )
    AverageSelfLoops = np.mean(NumberSelfLoops.astype(np.float64), axis=1)

    AverageSproutLength = np.mean(SproutLengths.astype(np.float64), axis=2)
    StDevSproutLength = np.std(SproutLengths.astype(np.float64), axis=2, ddof=0)
    AverageBranchLength = np.mean(BranchLengths.astype(np.float64), axis=2)
    StDevBranchLength = np.std(BranchLengths.astype(np.float64), axis=2, ddof=0)

    # ========================================================================
    # Plotting
    # ========================================================================
    h_val = Parameters['h']

    # --- Plot 1: Example Network with Overlay at Tf ---
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    overlay_data = (Networks[:, :, -1] > 0).astype(int) + \
                   2 * (PerfusedNetworks[:, :, -1] > 0).astype(int) + \
                   (TC_Solution[:, :, -1] > 0).astype(int)
    cmap1 = mcolors.ListedColormap(
        [[1, 1, 1], [218 / 255, 112 / 255, 214 / 255], [0, 0, 1], [1, 0, 0]]
    )
    im1 = ax1.imshow(
        overlay_data,
        extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
        origin='lower',
        cmap=cmap1,
        vmin=0, vmax=3,
        aspect='auto'
    )
    plt.colorbar(im1, ax=ax1)
    ax1.set_title(
        f'CA Model Network Created (Tip and Stalk Cells), Single Realization, t = {Parameters["Tf"]} s'
    )
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    plt.tight_layout()
    save_path = filename + '_1_ExampleNetworkwithOverlay@Tf.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 2: Example Network at Tf ---
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    im2 = ax2.imshow(
        Networks[:, :, -1],
        extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
        origin='lower',
        cmap='jet',
        aspect='auto'
    )
    plt.colorbar(im2, ax=ax2)
    ax2.set_title(
        f'CA Model Network Created (Tip and Stalk Cells), Single Realization, t = {Parameters["Tf"]} s'
    )
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    plt.tight_layout()
    save_path = filename + '_2_ExampleNetwork@Tf.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 3: Perfused Network at Tf ---
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    cmap3 = mcolors.ListedColormap([[1, 1, 1], [1, 0, 0]])
    im3 = ax3.imshow(
        PerfusedNetworks[:, :, -1].astype(int),
        extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
        origin='lower',
        cmap=cmap3,
        vmin=0, vmax=1,
        aspect='auto'
    )
    ax3.set_title(
        f'CA Model Perfused Network Created, Single Realization, t = {Parameters["Tf"]} s'
    )
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    plt.tight_layout()
    save_path = filename + '_3_ExamplePerfusedNetwork@Tf.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 4: Average 2D Tip Cell Network at Tf ---
    fig4, ax4 = plt.subplots(figsize=(8, 6))
    im4 = ax4.imshow(
        Average2DTipCellNetwork[:, :, -1],
        extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
        origin='lower',
        cmap='jet',
        aspect='auto'
    )
    plt.colorbar(im4, ax=ax4)
    ax4.set_title(
        f'Average 2D Tip Cell Network Created by CA Model over {Parameters["M"]} realizations, t = {Parameters["Tf"]} s'
    )
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    plt.tight_layout()
    save_path = filename + '_4_Average2DTCSolution@Tf.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 5: Average 2D Stalk Cell Network at Tf ---
    fig5, ax5 = plt.subplots(figsize=(8, 6))
    im5 = ax5.imshow(
        Average2DStalkCellNetwork[:, :, -1],
        extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
        origin='lower',
        cmap='jet',
        aspect='auto'
    )
    plt.colorbar(im5, ax=ax5)
    ax5.set_title(
        f'Average 2D Stalk Cell Network Created by CA Model over {Parameters["M"]} realizations, t = {Parameters["Tf"]} s'
    )
    ax5.set_xlabel('x')
    ax5.set_ylabel('y')
    plt.tight_layout()
    save_path = filename + '_5_Average2DECSolution@Tf.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 6: TC Column Average ---
    fig6, ax6 = plt.subplots(figsize=(8, 6))
    x_plot = np.linspace(0, h_val * (N - 1), N)
    step = 32
    for idx in range(step - 1, Lt, step):
        ax6.plot(x_plot, TC_ColumnAverage[:, idx], label=f't={Time[idx]:.2f}')
    ax6.set_title(
        f'CA Model Tip Cell Column Average over {Parameters["M"]} Realizations in increments of 0.5 seconds'
    )
    ax6.set_xlabel('x')
    ax6.set_ylabel('N(x,t)')
    ax6.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    save_path = filename + '_6_TC_ColumnAverage.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 7: EC Column Average ---
    fig7, ax7 = plt.subplots(figsize=(8, 6))
    for idx in range(step - 1, Lt, step):
        ax7.plot(x_plot, EC_ColumnAverage[:, idx], label=f't={Time[idx]:.2f}')
    ax7.set_title(
        f'CA Model Stalk Cell Column Average over {Parameters["M"]} Realizations in increments of 0.2 seconds'
    )
    ax7.set_xlabel('x')
    ax7.set_ylabel('E(x,t)')
    ax7.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    save_path = filename + '_7_EC_ColumnAverage.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 8: Perfused Cell Column Average ---
    fig8, ax8 = plt.subplots(figsize=(8, 6))
    for idx in range(step - 1, Lt, step):
        ax8.plot(x_plot, Perfused_ColumnAverage[:, idx], label=f't={Time[idx]:.2f}')
    ax8.set_title(
        f'CA Model Perfused Cell Column Average over {Parameters["M"]} Realizations in increments of 0.2 seconds'
    )
    ax8.set_xlabel('x')
    ax8.set_ylabel('Average Number of Cells')
    ax8.legend(fontsize=6, ncol=2)
    plt.tight_layout()
    save_path = filename + '_8_PerfusedCells_ColumnAverage.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 9: Number of Tip Cells vs Time ---
    fig9, ax9 = plt.subplots(figsize=(8, 6))
    ax9.plot(Time, np.mean(NumberofTipCellsTime.astype(np.float64), axis=1))
    ax9.set_title(
        f'Number of Tip Cells per Time, Average over {Parameters["M"]} Realizations'
    )
    ax9.set_xlabel('t')
    ax9.set_ylabel('N_TC')
    plt.tight_layout()
    save_path = filename + '_9_NumberTipCellsVsTime.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 10: Number of Self Loops vs Time ---
    fig10, ax10 = plt.subplots(figsize=(8, 6))
    ax10.plot(Time, np.mean(NumberSelfLoops.astype(np.float64), axis=1))
    ax10.set_title(
        f'Number of Self Loops that would have formed per Time, Average over {Parameters["M"]} Realizations'
    )
    ax10.set_xlabel('t')
    ax10.set_ylabel('N_self_loops')
    plt.tight_layout()
    save_path = filename + '_10_NumberSelfLoopsVsTime.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 11: Sprout Length Histogram ---
    fig11, ax11 = plt.subplots(figsize=(8, 6))
    ax11.bar(
        np.arange(1, AverageSproutLength.shape[0] + 1),
        AverageSproutLength[:, -1]
    )
    ax11.set_title(
        f'Average Sprout Length (original + branches) over {Parameters["M"]} Realizations @ t = {Parameters["Tf"]}s'
    )
    ax11.set_xlabel('Number of Cells in Sprout')
    ax11.set_ylabel('Average Number of Sprouts')
    plt.tight_layout()
    save_path = filename + '_11_SproutLengthHistogram.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 12: Branch Length Histogram ---
    fig12, ax12 = plt.subplots(figsize=(8, 6))
    ax12.bar(
        np.arange(1, AverageBranchLength.shape[0] + 1),
        AverageBranchLength[:, -1]
    )
    ax12.set_title(
        f'Average Length of Branches (not original sprout) over {Parameters["M"]} realizations @ t = {Parameters["Tf"]}s'
    )
    ax12.set_xlabel('Number of Cells in Branch')
    ax12.set_ylabel('Average Number of Branches')
    plt.tight_layout()
    save_path = filename + '_12_BranchLengthHistogram.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # --- Plot 13: Branch Event Histogram ---
    fig13, ax13 = plt.subplots(figsize=(8, 6))
    total_branch_events = np.sum(NumberofBranchEvents.astype(np.float64), axis=0)
    ax13.hist(total_branch_events, bins='auto')
    ax13.set_title(
        f'Histogram of Branching Events from {Parameters["M"]} Realizations'
    )
    ax13.set_xlabel('Number of Branching Events')
    ax13.set_ylabel('N_realizations')
    plt.tight_layout()
    save_path = filename + '_13_BranchEventHistogram.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")

    # ========================================================================
    # Statistics
    # ========================================================================
    Tf = Parameters['Tf']
    M = Parameters['M']

    print(f'\n=== STATISTICS ===')
    print(
        f'\nThe average total number of loops formed over {Tf} seconds and {M} realizations (no self-loops over 10 cells) is')
    print(f'{np.mean(TotalLoopsFormedNoSelfLoops)}')

    print('The standard deviation from this mean value is')
    print(f'{np.std(TotalLoopsFormedNoSelfLoops, ddof=0)}')

    print(f'\nThe average number of self-loops that would have formed over {M} realizations and {Tf} seconds is')
    sum_self_loops = np.sum(NumberSelfLoops.astype(np.float64), axis=0)
    print(f'{np.mean(sum_self_loops)}')

    print('The standard deviation from this mean value is')
    print(f'{np.std(sum_self_loops, ddof=0)}')

    sum_tip_tip = np.sum(NumberTipTipAnastomoses.astype(np.float64), axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio_tip_tip = sum_tip_tip / TotalLoopsFormedNoSelfLoops
        ratio_tip_tip = np.nan_to_num(ratio_tip_tip)

    print(
        f'\nThe average proportion of loops formed from tip-tip anastomosis events to total loops over {M} realizations and {Tf} seconds is')
    print(f'{np.nanmean(ratio_tip_tip)}')

    print('The standard deviation from this mean value is')
    print(f'{np.nanstd(ratio_tip_tip, ddof=0)}')

    sum_tip_sprout = np.sum(NumberTipSproutAnastomoses.astype(np.float64), axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio_tip_sprout = sum_tip_sprout / TotalLoopsFormedNoSelfLoops
        ratio_tip_sprout = np.nan_to_num(ratio_tip_sprout)

    print(
        f'\nThe average proportion of loops formed from tip-sprout anastomosis events to total loops over {M} realizations and {Tf} seconds is')
    print(f'{np.nanmean(ratio_tip_sprout)}')

    print('The standard deviation from this mean value is')
    print(f'{np.nanstd(ratio_tip_sprout, ddof=0)}')

    sum_backtracking = np.sum(NumberBacktrackingLoops.astype(np.float64), axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio_backtracking = sum_backtracking / sum_self_loops
        ratio_backtracking = np.nan_to_num(ratio_backtracking)

    print(
        f'\nThe average proportion of self-loops from backtracking to the number of self loops over {M} realizations and {Tf} seconds is')
    print(f'{np.nanmean(ratio_backtracking)}')

    print('The standard deviation from this mean value is')
    print(f'{np.nanstd(ratio_backtracking, ddof=0)}')

    SelfLoopsNoBacktracking = NumberSelfLoops.astype(np.int32) - NumberBacktrackingLoops.astype(np.int32)

    print(f'\nThe average total number of branches that formed over {Tf} seconds and {M} realizations is')
    sum_branches = np.sum(NumberofBranchEvents.astype(np.float64), axis=0)
    print(f'{np.mean(sum_branches)}')

    print('The standard deviation from this mean value is')
    print(f'{np.std(sum_branches, ddof=0)}')

    print(
        f'\nThe average number of self-loops that would have formed within {Tf} seconds and {M} realizations that are 11 cells long or more is')
    print(f'{np.mean(NumberofLargeSelfLoops.astype(np.float64))}')

    print('The standard deviation from this mean value is')
    print(f'{np.std(NumberofLargeSelfLoops.astype(np.float64), ddof=0)}')

    print('\nThe probability of having at least one sprout survive is')
    print(f'{np.mean(SproutsAliveYesNo.astype(np.float64))}')

    print('The standard deviation from this mean value is')
    print(f'{np.std(SproutsAliveYesNo.astype(np.float64), ddof=0)}')

    print(f'\nThe probability of reaching the tumor within {Tf} s is')
    print(f'{np.mean(ReachedTumorYesNo.astype(np.float64))}')

    print('The standard deviation from this mean value is')
    print(f'{np.std(ReachedTumorYesNo.astype(np.float64), ddof=0)}')

    print(f'\nThe average number of tip cells that have survived after {Tf} s is')
    print(f'{np.mean(NumberofTipCellsTime[-1, :].astype(np.float64))}')

    print('The standard deviation from this mean value is')
    print(f'{np.std(NumberofTipCellsTime[-1, :].astype(np.float64), ddof=0)}')

    # Summary Statistics Table
    stats_descriptions = [
        'Number of Total Loops',
        'Proportion of Tip-Tip Anastomosis Events',
        'Proportion of Tip-Sprout Anastomosis Events',
        'Number of Branch Events',
        'Number of Tip Cells at Final Time',
        'Proportion of Realizations with Surviving Sprouts at Final Time',
        'Proportion of Realizations that Reached the Tumor',
        'Number of Successful Self Loops > 10 cells',
        'Number of Failed Self Loops <= 10 cells (repeats possible)',
        'Proportion of Failed Self Loops Resulting from Backtracking'
    ]

    Mean_vals = [
        np.mean(TotalLoopsFormedNoSelfLoops),
        np.nanmean(ratio_tip_tip),
        np.nanmean(ratio_tip_sprout),
        np.mean(sum_branches),
        np.mean(NumberofTipCellsTime[-1, :].astype(np.float64)),
        np.mean(SproutsAliveYesNo.astype(np.float64)),
        np.mean(ReachedTumorYesNo.astype(np.float64)),
        np.mean(NumberofLargeSelfLoops.astype(np.float64)),
        np.mean(sum_self_loops),
        np.nanmean(ratio_backtracking)
    ]

    Std_vals = [
        np.std(TotalLoopsFormedNoSelfLoops, ddof=0),
        np.nanstd(ratio_tip_tip, ddof=0),
        np.nanstd(ratio_tip_sprout, ddof=0),
        np.std(sum_branches, ddof=0),
        np.std(NumberofTipCellsTime[-1, :].astype(np.float64), ddof=0),
        np.std(SproutsAliveYesNo.astype(np.float64), ddof=0),
        np.std(ReachedTumorYesNo.astype(np.float64), ddof=0),
        np.std(NumberofLargeSelfLoops.astype(np.float64), ddof=0),
        np.std(sum_self_loops, ddof=0),
        np.nanstd(ratio_backtracking, ddof=0)
    ]

    SummaryStatistics = pd.DataFrame({
        'Mean': Mean_vals,
        'Standard_Deviation': Std_vals
    }, index=stats_descriptions)

    print('\n--- Summary Statistics ---')
    print(SummaryStatistics)

    # Save summary statistics to Excel
    excel_path = filename + '_SummaryStatistics.xlsx'
    SummaryStatistics.to_excel(excel_path)
    print(f"\nSaved: {excel_path}")

    # ========================================================================
    # Write CSV Files
    # ========================================================================
    x_coords = np.linspace(0, 1, N)
    X_flat = np.tile(x_coords, N)
    Y_flat = np.repeat(x_coords, N)

    # Save 2D P-ABM results at t = 0.2
    i_02 = np.argmin(np.abs(Time - 0.2))
    csv_path = filename + '_Average2DStalkCellNetwork_t2.csv'
    np.savetxt(
        csv_path,
        np.column_stack([X_flat, Y_flat, Average2DStalkCellNetwork[:, :, i_02].flatten()]),
        delimiter=','
    )
    print(f"Saved: {csv_path}")

    csv_path = filename + '_Average2DTipCellNetwork_t2.csv'
    np.savetxt(
        csv_path,
        np.column_stack([X_flat, Y_flat, Average2DTipCellNetwork[:, :, i_02].flatten()]),
        delimiter=','
    )
    print(f"Saved: {csv_path}")

    for t_val in range(4, 21, 2):
        i_t = 1 + 16 * t_val
        if i_t < Lt:
            csv_path = filename + f'_Average2DStalkCellNetwork_t{t_val}.csv'
            np.savetxt(
                csv_path,
                np.column_stack([X_flat, Y_flat, Average2DStalkCellNetwork[:, :, i_t].flatten()]),
                delimiter=','
            )
            print(f"Saved: {csv_path}")

            csv_path = filename + f'_Average2DTipCellNetwork_t{t_val}.csv'
            np.savetxt(
                csv_path,
                np.column_stack([X_flat, Y_flat, Average2DTipCellNetwork[:, :, i_t].flatten()]),
                delimiter=','
            )
            print(f"Saved: {csv_path}")

    # Save column averaged 1D results
    csv_path = filename + '_1DTipCellNetworkIC_t2.csv'
    np.savetxt(
        csv_path,
        np.column_stack([x_coords, TC_ColumnAverage[:, i_02]]),
        delimiter=','
    )
    print(f"Saved: {csv_path}")

    csv_path = filename + '_1DStalkCellNetworkIC_t2.csv'
    np.savetxt(
        csv_path,
        np.column_stack([x_coords, EC_ColumnAverage[:, i_02]]),
        delimiter=','
    )
    print(f"Saved: {csv_path}")

    for t_val in range(4, 21, 2):
        i_t = 1 + 16 * t_val
        if i_t < Lt:
            csv_path = filename + f'_Average1DTipCellNetwork_t{t_val}.csv'
            np.savetxt(
                csv_path,
                np.column_stack([x_coords, TC_ColumnAverage[:, i_t]]),
                delimiter=','
            )
            print(f"Saved: {csv_path}")

            csv_path = filename + f'_Average1DStalkCellNetwork_t{t_val}.csv'
            np.savetxt(
                csv_path,
                np.column_stack([x_coords, EC_ColumnAverage[:, i_t]]),
                delimiter=','
            )
            print(f"Saved: {csv_path}")

    # ========================================================================
    # Write Video Files
    # ========================================================================
    if make_videos:
        PillayCA_WriteVideos(
            filename, Networks, PerfusedNetworks, BranchLengths,
            SproutLengths, Time, Average2DStalkCellNetwork,
            Average2DTipCellNetwork, TC_Solution, Parameters
        )
    else:
        print("Video üretimi atlandı (make_videos=False).")

    print(f"\n{'=' * 60}")
    print("ALL FILES SAVED SUCCESSFULLY")
    print(f"{'=' * 60}\n")

    # --- Tarama için özet metrikler sözlüğü ---
    summary_metrics = {
        'Mg': Mg,
        'M': M,
        'f': f,
        'reached_tumor': np.mean(ReachedTumorYesNo.astype(np.float64)),
        'reached_tumor_std': np.std(ReachedTumorYesNo.astype(np.float64), ddof=0),
        'total_loops': np.mean(TotalLoopsFormedNoSelfLoops),
        'total_loops_std': np.std(TotalLoopsFormedNoSelfLoops, ddof=0),
        'tip_cells_final': np.mean(NumberofTipCellsTime[-1, :].astype(np.float64)),
        'tip_cells_final_std': np.std(NumberofTipCellsTime[-1, :].astype(np.float64), ddof=0),
        'branch_events': np.mean(np.sum(NumberofBranchEvents.astype(np.float64), axis=0)),
        'sprouts_alive': np.mean(SproutsAliveYesNo.astype(np.float64)),
    }

    return summary_metrics, (TC_ColumnAverages, EC_ColumnAverages, TC_ColumnAverage,
            EC_ColumnAverage, NumberSelfLoops, AverageSelfLoops,
            NumberTipTipAnastomoses, NumberTipSproutAnastomoses,
            NumberofTipCellsTime, NumberofBranchEvents, SproutLengths,
            AverageSproutLength, StDevSproutLength, AverageBranchLength,
            StDevBranchLength, NumberBacktrackingLoops, BranchLengths,
            SelfLoopsNoBacktracking, NumberofLargeSelfLoops, Networks,
            PerfusedNetworks, Perfused_ColumnAverages,
            Perfused_ColumnAverage, Average2DTipCellNetwork,
            Average2DStalkCellNetwork, SurvivingSprouts_LateralMovement,
            SurvivingSprouts_LengthofSprout,
            SurvivingSprouts_RatioofLateralMovement,
            SproutsAliveYesNo, ReachedTumorYesNo, TC_Solution,
            EC_Solution, SummaryStatistics, Parameters, Time)


def Pillay_2017_CA(c, Parameters):
    """
    2D CA Model from Pillay et al.
    """
    N = Parameters['N']
    Q = Parameters['Q']
    dt = Parameters['dt']
    Tf = Parameters['Tf']
    P_m = Parameters['P_m']
    P_p = Parameters['P_p']
    k = Parameters['k']
    a_n = Parameters['a_n']
    a_e = Parameters['a_e']
    EC_Branching_YesNo = Parameters['EC_Branching_YesNo']

    Time = np.arange(0, Tf + dt / 2, dt)
    Lt = len(Time)

    # Initial Condition
    tc_rows = np.arange(1, N, 2)
    TC_Matrix = np.column_stack([tc_rows, np.zeros(len(tc_rows), dtype=np.int32)])

    num_initial_tc = TC_Matrix.shape[0]

    Network = np.zeros((N, N, Lt), dtype=np.uint8)
    for i in range(num_initial_tc):
        Network[TC_Matrix[i, 0], TC_Matrix[i, 1], 0] += 1

    TC_Solution = Network.copy()
    EC_Solution = np.zeros((N, N, Lt), dtype=np.uint8)

    NumberofSelfLoops = np.zeros(Lt, dtype=np.uint16)
    NumberTipTipAnastomoses = np.zeros(Lt, dtype=np.uint16)
    NumberTipSproutAnastomoses = np.zeros(Lt, dtype=np.uint16)
    NumberofBackTrackingLoops = np.zeros(Lt, dtype=np.uint16)
    NumberofLargeSelfLoops = np.uint16(0)

    Sprouts = [[] for _ in range(num_initial_tc)]
    Path_History = [[] for _ in range(num_initial_tc)]

    NumberofBranchEvents = np.zeros(Lt, dtype=np.uint16)
    BranchLengths = np.zeros((Q, Lt), dtype=np.uint16)
    Branch_EC_Counter = []
    BranchIndices = []

    EC_Counter = np.zeros(num_initial_tc, dtype=np.int32)
    NumberofTipCells = np.zeros(Lt, dtype=np.uint16)
    NumberofTipCells[0] = num_initial_tc

    SproutLengths = np.zeros((Q, Lt), dtype=np.uint16)
    if num_initial_tc > 0 and num_initial_tc < Q:
        SproutLengths[0, 0] = num_initial_tc

    PerfusedNetwork = np.zeros((N, N, Lt), dtype=bool)
    PerfusedNetworkSubs = []

    TC_list = TC_Matrix.tolist()
    EC_Counter_list = EC_Counter.tolist()

    t = 0
    while t < Lt - 1:
        Network[:, :, t + 1] = Network[:, :, t]
        PerfusedNetwork[:, :, t + 1] = PerfusedNetwork[:, :, t]
        EC_Solution[:, :, t + 1] = EC_Solution[:, :, t] + EC_Solution[:, :, t + 1]
        TC_Solution[:, :, t + 1] = TC_Solution[:, :, t]

        SproutLengths[:, t + 1] = SproutLengths[:, t + 1] + SproutLengths[:, t]
        BranchLengths[:, t + 1] = BranchLengths[:, t + 1] + BranchLengths[:, t]

        num_tc = len(TC_list)

        if num_tc != 0:
            # Movement/Anastomosis
            R1 = np.random.randint(0, num_tc, size=num_tc).tolist()
            invalid_set = set()
            indices_to_delete = []

            for ii in range(len(R1)):
                r_idx = R1[ii]
                if r_idx is None or r_idx in invalid_set:
                    continue
                if r_idx >= len(TC_list):
                    continue

                r = np.random.rand()
                if r <= P_m:
                    tc_row = TC_list[r_idx][0]
                    tc_col = TC_list[r_idx][1]

                    EC_Counter_list[r_idx] += 1
                    Sprouts[r_idx].append([tc_row, tc_col])

                    Path_History[r_idx].insert(0, [tc_row, tc_col])
                    if len(Path_History[r_idx]) > 10:
                        Path_History[r_idx] = Path_History[r_idx][:10]

                    EC_Solution[tc_row, tc_col, t + 1] += 1
                    TC_Solution[tc_row, tc_col, t + 1] -= 1

                    for bi in range(len(BranchIndices)):
                        if BranchIndices[bi] == r_idx:
                            Branch_EC_Counter[bi] += 1

                    # Movement
                    S = np.random.rand()

                    if tc_col != 0 and tc_col != N - 1 and tc_row != 0 and tc_row != N - 1:
                        g_x = k * (c[tc_row, tc_col + 1] - c[tc_row, tc_col - 1])
                        g_y = k * (c[tc_row + 1, tc_col] - c[tc_row - 1, tc_col])
                    else:
                        if tc_col == 0:
                            g_x = k * (c[tc_row, tc_col + 2] - c[tc_row, tc_col])
                        elif tc_col == N - 1:
                            g_x = k * (c[tc_row, tc_col] - c[tc_row, tc_col - 2])
                        else:
                            g_x = k * (c[tc_row, tc_col + 1] - c[tc_row, tc_col - 1])

                        if tc_row == 0:
                            g_y = k * (c[tc_row + 2, tc_col] - c[tc_row, tc_col])
                        elif tc_row == N - 1:
                            g_y = k * (c[tc_row, tc_col] - c[tc_row - 2, tc_col])
                        else:
                            g_y = k * (c[tc_row + 1, tc_col] - c[tc_row - 1, tc_col])

                    g_x = max(-1.0, min(1.0, g_x))
                    g_y = max(-1.0, min(1.0, g_y))

                    new_row = tc_row
                    new_col = tc_col

                    if S < (1 - g_x) / 4:
                        if tc_col != 0:
                            new_col = tc_col - 1
                    elif S < 0.5:
                        if tc_col != N - 1:
                            new_col = tc_col + 1
                    elif S < 0.5 + (1 - g_y) / 4:
                        if tc_row != 0:
                            new_row = tc_row - 1
                    else:
                        if tc_row != N - 1:
                            new_row = tc_row + 1

                    TC_list[r_idx] = [new_row, new_col]

                    old_len = EC_Counter_list[r_idx] - 1
                    new_len = EC_Counter_list[r_idx]
                    if old_len >= 0 and old_len < Q:
                        SproutLengths[old_len, t + 1] -= 1
                    if new_len < Q:
                        SproutLengths[new_len, t + 1] += 1

                    for bi in range(len(BranchIndices)):
                        if BranchIndices[bi] == r_idx:
                            old_bl = Branch_EC_Counter[bi] - 1
                            new_bl = Branch_EC_Counter[bi]
                            if old_bl >= 0 and old_bl < Q:
                                BranchLengths[old_bl, t + 1] -= 1
                            if new_bl < Q:
                                BranchLengths[new_bl, t + 1] += 1

                    AnastomosisEventOccurred = False

                    # Tip-to-Tip
                    if a_n:
                        matching = [j for j in range(len(TC_list))
                                    if j != r_idx and j not in invalid_set
                                    and TC_list[j] == TC_list[r_idx]]
                        if len(matching) > 0:
                            all_colliders = [r_idx] + matching
                            NumberTipTipAnastomoses[t + 1] += 1

                            TC_Solution[new_row, new_col, t + 1] -= len(matching)
                            EC_Solution[new_row, new_col, t + 1] += 1

                            Sprouts[r_idx].append([new_row, new_col])
                            EC_Counter_list[r_idx] += 1

                            for iq in all_colliders:
                                for sp in Sprouts[iq]:
                                    PerfusedNetworkSubs.append(sp)
                                if iq != r_idx:
                                    PerfusedNetworkSubs.append(TC_list[iq])

                            for bi in range(len(BranchIndices)):
                                if BranchIndices[bi] in all_colliders:
                                    BranchIndices[bi] = -1
                                    Branch_EC_Counter[bi] = -1

                            for idx in all_colliders:
                                invalid_set.add(idx)
                                indices_to_delete.append(idx)
                                for jj in range(ii + 1, len(R1)):
                                    if R1[jj] == idx:
                                        R1[jj] = None

                            AnastomosisEventOccurred = True

                    # Tip-to-Sprout
                    if (a_e and not AnastomosisEventOccurred and
                            EC_Solution[new_row, new_col, t + 1] > 0 and
                            TC_Solution[new_row, new_col, t + 1] == 0):

                        current_pos = [new_row, new_col]
                        is_self_loop = current_pos in Path_History[r_idx]

                        if not is_self_loop:
                            NumberTipSproutAnastomoses[t + 1] += 1

                            if EC_Counter_list[r_idx] >= 11:
                                recent_10 = Sprouts[r_idx][-10:] if len(Sprouts[r_idx]) >= 10 else Sprouts[r_idx]
                                if current_pos not in recent_10:
                                    NumberofLargeSelfLoops += 1

                            if not PerfusedNetwork[new_row, new_col, t + 1]:
                                for sp in Sprouts[r_idx]:
                                    PerfusedNetworkSubs.append(sp)
                                PerfusedNetworkSubs.append(current_pos)

                                for iv in range(len(Sprouts)):
                                    if iv != r_idx and iv not in invalid_set:
                                        if current_pos in Sprouts[iv]:
                                            for ei in range(len(Sprouts[iv]) - 1, -1, -1):
                                                if Sprouts[iv][ei] == current_pos:
                                                    for sp in Sprouts[iv][:ei + 1]:
                                                        PerfusedNetworkSubs.append(sp)
                                                    break
                                            break
                            else:
                                for sp in Sprouts[r_idx]:
                                    PerfusedNetworkSubs.append(sp)

                            for bi in range(len(BranchIndices)):
                                if BranchIndices[bi] == r_idx:
                                    BranchIndices[bi] = -1
                                    Branch_EC_Counter[bi] = -1

                            invalid_set.add(r_idx)
                            indices_to_delete.append(r_idx)
                            for jj in range(ii + 1, len(R1)):
                                if R1[jj] == r_idx:
                                    R1[jj] = None

                            AnastomosisEventOccurred = True
                        else:
                            NumberofSelfLoops[t + 1] += 1

                            if EC_Counter_list[r_idx] > 1 and len(Path_History[r_idx]) >= 2:
                                if current_pos == Path_History[r_idx][1]:
                                    NumberofBackTrackingLoops[t + 1] += 1

                            Network[new_row, new_col, t + 1] += 1
                            TC_Solution[new_row, new_col, t + 1] += 1

                    if not AnastomosisEventOccurred and r_idx not in invalid_set:
                        Network[new_row, new_col, t + 1] += 1
                        TC_Solution[new_row, new_col, t + 1] += 1

            if indices_to_delete:
                indices_to_delete = sorted(set(indices_to_delete), reverse=True)

                for del_idx in sorted(indices_to_delete):
                    for bi in range(len(BranchIndices)):
                        if BranchIndices[bi] > del_idx:
                            BranchIndices[bi] -= 1

                for del_idx in indices_to_delete:
                    if del_idx < len(TC_list):
                        del TC_list[del_idx]
                        del EC_Counter_list[del_idx]
                        del Sprouts[del_idx]
                        del Path_History[del_idx]

                valid_branch = [(bi, bc) for bi, bc in zip(BranchIndices, Branch_EC_Counter)
                                if bi >= 0 and bc >= 0]
                if valid_branch:
                    BranchIndices, Branch_EC_Counter = zip(*valid_branch)
                    BranchIndices = list(BranchIndices)
                    Branch_EC_Counter = list(Branch_EC_Counter)
                else:
                    BranchIndices = []
                    Branch_EC_Counter = []

        # Branching
        num_tc = len(TC_list)
        if num_tc != 0:
            R2 = np.random.randint(0, num_tc, size=num_tc).tolist()
            branched_set = set()

            for jj in range(len(R2)):
                r_idx = R2[jj]
                if r_idx is None or r_idx in branched_set:
                    continue
                if r_idx >= len(TC_list):
                    continue

                r = np.random.rand()
                tc_row = TC_list[r_idx][0]
                tc_col = TC_list[r_idx][1]

                P_b = P_p * c[tc_row, tc_col]

                if r <= P_b:
                    NumberofBranchEvents[t + 1] += 1
                    Sprouts[r_idx].append([tc_row, tc_col])

                    if EC_Branching_YesNo:
                        Network[tc_row, tc_col, t + 1] += 1
                        EC_Solution[tc_row, tc_col, t + 1] += 1
                        old_len = EC_Counter_list[r_idx] + 1
                        if old_len < Q:
                            SproutLengths[old_len, t + 1] -= 1
                        if old_len + 1 < Q:
                            SproutLengths[old_len + 1, t + 1] += 1

                    Network[tc_row, tc_col, t + 1] -= 1
                    TC_Solution[tc_row, tc_col, t + 1] -= 1

                    if tc_row != 0:
                        TC_list[r_idx] = [tc_row - 1, tc_col]

                    Network[TC_list[r_idx][0], TC_list[r_idx][1], t + 1] += 1
                    TC_Solution[TC_list[r_idx][0], TC_list[r_idx][1], t + 1] += 1

                    if tc_row + 2 <= N - 1:
                        new_tc = [tc_row + 2, tc_col]
                    else:
                        new_tc = [min(tc_row + 1, N - 1), tc_col]

                    TC_list.append(new_tc)
                    Network[new_tc[0], new_tc[1], t + 1] += 1
                    TC_Solution[new_tc[0], new_tc[1], t + 1] += 1

                    Sprouts.append(list(Sprouts[r_idx]))
                    Path_History.append(list(Path_History[r_idx]))

                    if EC_Branching_YesNo:
                        Path_History[r_idx].insert(0, [tc_row, tc_col])
                        if len(Path_History[r_idx]) > 10:
                            Path_History[r_idx] = Path_History[r_idx][:10]
                        Path_History[-1] = list(Path_History[r_idx])
                        EC_Counter_list[r_idx] += 1

                    Path_History[r_idx].insert(0, TC_list[r_idx])
                    if len(Path_History[r_idx]) > 10:
                        Path_History[r_idx] = Path_History[r_idx][:10]
                    Path_History[-1].insert(0, new_tc)
                    if len(Path_History[-1]) > 10:
                        Path_History[-1] = Path_History[-1][:10]

                    EC_Counter_list.append(EC_Counter_list[r_idx])

                    if 0 < Q:
                        BranchLengths[0, t + 1] += 2

                    new_len = EC_Counter_list[r_idx] + 1
                    if new_len < Q:
                        SproutLengths[new_len, t + 1] += 1

                    new_branch_idx = len(TC_list) - 1
                    if r_idx not in BranchIndices:
                        BranchIndices.append(r_idx)
                        Branch_EC_Counter.append(0)
                        BranchIndices.append(new_branch_idx)
                        Branch_EC_Counter.append(0)
                    else:
                        for bi in range(len(BranchIndices)):
                            if BranchIndices[bi] == r_idx:
                                Branch_EC_Counter[bi] = 0
                        BranchIndices.append(new_branch_idx)
                        Branch_EC_Counter.append(0)

                    branched_set.add(r_idx)
                    for kk in range(jj + 1, len(R2)):
                        if R2[kk] == r_idx:
                            R2[kk] = None

        if len(PerfusedNetworkSubs) > 0:
            for sub in PerfusedNetworkSubs:
                PerfusedNetwork[sub[0], sub[1], t + 1] = True
            PerfusedNetworkSubs = []

        NumberofTipCells[t + 1] = len(TC_list)

        if np.sum(Network[:, -1, t + 1]) != 0 or len(TC_list) == 0:
            for future_t in range(t + 2, Lt):
                Network[:, :, future_t] = Network[:, :, t + 1]
                PerfusedNetwork[:, :, future_t] = PerfusedNetwork[:, :, t + 1]
                TC_Solution[:, :, future_t] = TC_Solution[:, :, t + 1]
                EC_Solution[:, :, future_t] = EC_Solution[:, :, t + 1]
                NumberofTipCells[future_t] = NumberofTipCells[t + 1]
                SproutLengths[:, future_t] = SproutLengths[:, t + 1]
                BranchLengths[:, future_t] = BranchLengths[:, t + 1]
            break

        t += 1

    # Collect Final Data
    LateralMovement = np.zeros(len(TC_list))
    LengthofSprout = np.zeros(len(TC_list))
    RatioofLateralMovement = np.zeros(len(TC_list))
    for vi in range(len(TC_list)):
        LateralMovement[vi] = EC_Counter_list[vi] + 1 - TC_list[vi][1]
        LengthofSprout[vi] = EC_Counter_list[vi] + 1
        if LengthofSprout[vi] > 0:
            RatioofLateralMovement[vi] = LateralMovement[vi] / LengthofSprout[vi]

    SurvivingSproutsYesNo = len(TC_list) > 0
    ReachedTumorYesNo = np.sum(Network[:, -1, -1]) > 0

    TC_ColumnAverage = np.mean(TC_Solution.astype(np.float64), axis=0)
    EC_ColumnAverage = np.mean(EC_Solution.astype(np.float64), axis=0)
    Perfused_ColumnAverage = np.mean(PerfusedNetwork.astype(np.float64), axis=0)

    if len(TC_list) > 0:
        TC_Matrix_out = np.array(TC_list, dtype=np.int32)
    else:
        TC_Matrix_out = np.zeros((0, 2), dtype=np.int32)

    return (Time, Sprouts, TC_ColumnAverage, EC_ColumnAverage, Network,
            NumberofSelfLoops, NumberTipTipAnastomoses, NumberTipSproutAnastomoses,
            NumberofTipCells, NumberofBranchEvents, SproutLengths,
            NumberofBackTrackingLoops, BranchLengths, NumberofLargeSelfLoops,
            PerfusedNetwork, Perfused_ColumnAverage, TC_Matrix_out,
            TC_Solution, EC_Solution, LateralMovement, LengthofSprout,
            RatioofLateralMovement, SurvivingSproutsYesNo, ReachedTumorYesNo)


def PillayCA_WriteVideos(filename, Networks, PerfusedNetworks, BranchLengths,
                         SproutLengths, Time, Average2DStalkCellNetwork,
                         Average2DTipCellNetwork, TC_Solution, Parameters):
    """
    Write video files using collected data.
    """
    N = Parameters['N']
    h_val = Parameters['h']
    Q = Parameters['Q']
    Lt = len(Time)

    try:
        writer = FFMpegWriter(fps=5, bitrate=1800)

        # Video 1
        fig_v, (ax_v1, ax_v2) = plt.subplots(2, 1, figsize=(10, 8))
        im_v1 = ax_v1.imshow(
            Networks[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1, np.max(Networks))
        )
        plt.colorbar(im_v1, ax=ax_v1, label='Number of Cells')
        ax_v1.set_xlabel('x')
        ax_v1.set_ylabel('y')
        title_v1 = ax_v1.set_title(f'Network @ t = {Time[0]:.5f} s')

        bars_v2 = ax_v2.bar(np.arange(1, Q + 1),
                            SproutLengths[:, 0, -1] if SproutLengths.ndim == 3 else SproutLengths[:, 0])
        ax_v2.set_xlabel('Length of Sprouts, in Number of Cells')
        ax_v2.set_ylabel('Number of Sprouts')
        ax_v2.set_xlim([0, Q])

        video_path = filename + '_ExampleNetwork-with-VesselLengths.mp4'
        with writer.saving(fig_v, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_v1.set_data(Networks[:, :, frame_idx])
                title_v1.set_text(f'Network @ t = {Time[frame_idx]:.5f} s')
                sl_data = SproutLengths[:, frame_idx, -1] if SproutLengths.ndim == 3 else SproutLengths[:, frame_idx]
                for bar, val in zip(bars_v2, sl_data):
                    bar.set_height(val)
                writer.grab_frame()
        plt.close(fig_v)
        print(f'Video saved: {video_path}')

        # Video 2
        fig_g, (ax_g1, ax_g2) = plt.subplots(2, 1, figsize=(10, 8))
        im_g1 = ax_g1.imshow(
            Networks[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1, np.max(Networks))
        )
        plt.colorbar(im_g1, ax=ax_g1, label='Number of Cells')
        ax_g1.set_xlabel('x')
        ax_g1.set_ylabel('y')
        title_g1 = ax_g1.set_title(f'Network @ t = {Time[0]:.5f} s')

        bars_g2 = ax_g2.bar(np.arange(1, Q + 1), np.zeros(Q))
        ax_g2.set_xlabel('Length of Branches, in Number of Cells')
        ax_g2.set_ylabel('Number of Branches')
        ax_g2.set_xlim([0, 100])
        ax_g2.set_ylim([0, 10])

        video_path = filename + '_ExampleNetwork-with-BranchLengths.mp4'
        with writer.saving(fig_g, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_g1.set_data(Networks[:, :, frame_idx])
                title_g1.set_text(f'Network @ t = {Time[frame_idx]:.5f} s')
                bl_data = BranchLengths[:, frame_idx, -1] if BranchLengths.ndim == 3 else BranchLengths[:, frame_idx]
                for bar, val in zip(bars_g2, bl_data):
                    bar.set_height(val)
                writer.grab_frame()
        plt.close(fig_g)
        print(f'Video saved: {video_path}')

        # Video 3
        fig_h, ax_h = plt.subplots(figsize=(8, 6))
        im_h = ax_h.imshow(
            Networks[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1, np.max(Networks))
        )
        plt.colorbar(im_h, ax=ax_h, label='Number of Cells')
        ax_h.set_xlabel('x')
        ax_h.set_ylabel('y')
        title_h = ax_h.set_title(f'Network @ t = {Time[0]:.5f} s')

        video_path = filename + '_ExampleNetworkOnly.mp4'
        with writer.saving(fig_h, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_h.set_data(Networks[:, :, frame_idx])
                title_h.set_text(f'Network @ t = {Time[frame_idx]:.5f} s')
                writer.grab_frame()
        plt.close(fig_h)
        print(f'Video saved: {video_path}')

        # Video 4
        fig_k, ax_k = plt.subplots(figsize=(8, 6))
        cmap_k = mcolors.ListedColormap([[1, 1, 1], [1, 0, 0]])
        im_k = ax_k.imshow(
            PerfusedNetworks[:, :, 0].astype(int),
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap=cmap_k, aspect='auto',
            vmin=0, vmax=1
        )
        ax_k.set_xlabel('x')
        ax_k.set_ylabel('y')
        title_k = ax_k.set_title(f'Perfused Network @ t = {Time[0]:.5f} s')

        video_path = filename + '_PerfusedNetworkOnly.mp4'
        with writer.saving(fig_k, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_k.set_data(PerfusedNetworks[:, :, frame_idx].astype(int))
                title_k.set_text(f'Perfused Network @ t = {Time[frame_idx]:.5f} s')
                writer.grab_frame()
        plt.close(fig_k)
        print(f'Video saved: {video_path}')

        # Video 5
        fig_l, ax_l = plt.subplots(figsize=(8, 6))
        im_l = ax_l.imshow(
            Average2DTipCellNetwork[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1e-10, np.max(Average2DTipCellNetwork[:, :, -1]))
        )
        plt.colorbar(im_l, ax=ax_l, label='Number of Cells')
        ax_l.set_xlabel('x')
        ax_l.set_ylabel('y')
        title_l = ax_l.set_title(f'Average TC Network @ t = {Time[0]:.5f} s')

        video_path = filename + '_Average2DTipCellNetwork.mp4'
        with writer.saving(fig_l, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_l.set_data(Average2DTipCellNetwork[:, :, frame_idx])
                title_l.set_text(f'Average TC Network @ t = {Time[frame_idx]:.5f} s')
                writer.grab_frame()
        plt.close(fig_l)
        print(f'Video saved: {video_path}')

        # Video 6
        fig_m, ax_m = plt.subplots(figsize=(8, 6))
        im_m = ax_m.imshow(
            Average2DStalkCellNetwork[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1e-10, np.max(Average2DStalkCellNetwork))
        )
        plt.colorbar(im_m, ax=ax_m, label='Number of Cells')
        ax_m.set_xlabel('x')
        ax_m.set_ylabel('y')
        title_m = ax_m.set_title(f'Average EC Network @ t = {Time[0]:.5f} s')

        video_path = filename + '_Average2DStalkCellNetwork.mp4'
        with writer.saving(fig_m, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_m.set_data(Average2DStalkCellNetwork[:, :, frame_idx])
                title_m.set_text(f'Average EC Network @ t = {Time[frame_idx]:.5f} s')
                writer.grab_frame()
        plt.close(fig_m)
        print(f'Video saved: {video_path}')

        # Video 7
        fig_n, (ax_n1, ax_n2) = plt.subplots(2, 1, figsize=(10, 8))
        im_n1 = ax_n1.imshow(
            Average2DTipCellNetwork[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1e-10, np.max(Average2DTipCellNetwork[:, :, -1]))
        )
        plt.colorbar(im_n1, ax=ax_n1, label='Number of Cells')
        ax_n1.set_xlabel('x')
        ax_n1.set_ylabel('y')
        title_n1 = ax_n1.set_title(f'Average TC Network @ t = {Time[0]:.5f} s')

        im_n2 = ax_n2.imshow(
            Networks[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1, np.max(Networks))
        )
        plt.colorbar(im_n2, ax=ax_n2, label='Number of Cells')
        ax_n2.set_xlabel('x')
        ax_n2.set_ylabel('y')
        title_n2 = ax_n2.set_title(f'Network @ t = {Time[0]:.5f} s')

        video_path = filename + '_AverageTCWithExampleNetwork.mp4'
        with writer.saving(fig_n, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_n1.set_data(Average2DTipCellNetwork[:, :, frame_idx])
                title_n1.set_text(f'Average TC Network @ t = {Time[frame_idx]:.5f} s')
                im_n2.set_data(Networks[:, :, frame_idx])
                title_n2.set_text(f'Network @ t = {Time[frame_idx]:.5f} s')
                writer.grab_frame()
        plt.close(fig_n)
        print(f'Video saved: {video_path}')

        # Video 8
        fig_r, (ax_r1, ax_r2) = plt.subplots(2, 1, figsize=(10, 8))
        im_r1 = ax_r1.imshow(
            Average2DStalkCellNetwork[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1e-10, np.max(Average2DStalkCellNetwork))
        )
        plt.colorbar(im_r1, ax=ax_r1, label='Number of Cells')
        ax_r1.set_xlabel('x')
        ax_r1.set_ylabel('y')
        title_r1 = ax_r1.set_title(f'Average EC Network @ t = {Time[0]:.5f} s')

        im_r2 = ax_r2.imshow(
            Networks[:, :, 0],
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap='jet', aspect='auto',
            vmin=0, vmax=max(1, np.max(Networks))
        )
        plt.colorbar(im_r2, ax=ax_r2, label='Number of Cells')
        ax_r2.set_xlabel('x')
        ax_r2.set_ylabel('y')
        title_r2 = ax_r2.set_title(f'Network @ t = {Time[0]:.5f} s')

        video_path = filename + '_AverageECWithExampleNetwork.mp4'
        with writer.saving(fig_r, video_path, dpi=100):
            for frame_idx in range(Lt):
                im_r1.set_data(Average2DStalkCellNetwork[:, :, frame_idx])
                title_r1.set_text(f'Average EC Network @ t = {Time[frame_idx]:.5f} s')
                im_r2.set_data(Networks[:, :, frame_idx])
                title_r2.set_text(f'Network @ t = {Time[frame_idx]:.5f} s')
                writer.grab_frame()
        plt.close(fig_r)
        print(f'Video saved: {video_path}')

        # Video 9
        fig_u, ax_u = plt.subplots(figsize=(8, 6))
        cmap_u = mcolors.ListedColormap(
            [[1, 1, 1], [218 / 255, 112 / 255, 214 / 255], [0, 0, 1], [1, 0, 0]]
        )
        overlay_0 = (Networks[:, :, 0] > 0).astype(int) + \
                    2 * (PerfusedNetworks[:, :, 0] > 0).astype(int) + \
                    (TC_Solution[:, :, 0] > 0).astype(int)
        im_u = ax_u.imshow(
            overlay_0,
            extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
            origin='lower', cmap=cmap_u, aspect='auto',
            vmin=0, vmax=3
        )
        ax_u.set_xlabel('x')
        ax_u.set_ylabel('y')
        title_u = ax_u.set_title(f'Example Network w/Overlay @ t = {Time[0]:.5f} s')

        video_path = filename + '_NetworkOverlayPerfusion+TC.mp4'
        with writer.saving(fig_u, video_path, dpi=100):
            for frame_idx in range(Lt):
                overlay = (Networks[:, :, frame_idx] > 0).astype(int) + \
                          2 * (PerfusedNetworks[:, :, frame_idx] > 0).astype(int) + \
                          (TC_Solution[:, :, frame_idx] > 0).astype(int)
                im_u.set_data(overlay)
                title_u.set_text(f'Example Network w/Overlay @ t = {Time[frame_idx]:.5f} s')
                writer.grab_frame()
        plt.close(fig_u)
        print(f'Video saved: {video_path}')

    except Exception as e:
        print(f'Warning: Could not create videos ({e}). Saving key frames as images instead.')

        frame_indices = [0, Lt // 4, Lt // 2, 3 * Lt // 4, Lt - 1]
        for fi in frame_indices:
            # Network
            fig_frame, ax_frame = plt.subplots(figsize=(8, 6))
            ax_frame.imshow(
                Networks[:, :, fi],
                extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
                origin='lower', cmap='jet', aspect='auto'
            )
            ax_frame.set_title(f'Network @ t = {Time[fi]:.5f} s')
            ax_frame.set_xlabel('x')
            ax_frame.set_ylabel('y')
            plt.colorbar(ax_frame.images[0], ax=ax_frame)
            plt.tight_layout()
            img_path = filename + f'_Network_frame_{fi}.png'
            plt.savefig(img_path, dpi=150)
            plt.close()
            print(f"Saved image: {img_path}")

            # Overlay
            fig_frame2, ax_frame2 = plt.subplots(figsize=(8, 6))
            overlay = (Networks[:, :, fi] > 0).astype(int) + \
                      2 * (PerfusedNetworks[:, :, fi] > 0).astype(int) + \
                      (TC_Solution[:, :, fi] > 0).astype(int)
            cmap_o = mcolors.ListedColormap(
                [[1, 1, 1], [218 / 255, 112 / 255, 214 / 255], [0, 0, 1], [1, 0, 0]]
            )
            ax_frame2.imshow(
                overlay,
                extent=[0, h_val * (N - 1), 0, h_val * (N - 1)],
                origin='lower', cmap=cmap_o, aspect='auto',
                vmin=0, vmax=3
            )
            ax_frame2.set_title(f'Overlay @ t = {Time[fi]:.5f} s')
            ax_frame2.set_xlabel('x')
            ax_frame2.set_ylabel('y')
            plt.tight_layout()
            img_path = filename + f'_Overlay_frame_{fi}.png'
            plt.savefig(img_path, dpi=150)
            plt.close()
            print(f"Saved image: {img_path}")

        print('Key frames saved as images.')

if __name__ == '__main__':
    import time

    # ========================================================================
    # HER KONSANTRASYON İÇİN M=500, TÜM ÇIKTILAR (video + plot + csv)
    # Her konsantrasyon tek tek, sırayla. Biri bitince diğerine geçer.
    # ========================================================================
    mg_values = [0.8, 2.5, 5.0, 6.0, 7.0, 7.5, 8.0, 10.0, 12.0, 15.0]
    M_scan = 500

    scan_results = []
    t_start_all = time.time()

    for i, mg in enumerate(mg_values):
        print(f"\n{'#' * 60}")
        print(f"# KOŞU {i + 1}/{len(mg_values)}:  [Mg] = {mg} mM,  M = {M_scan}")
        print(f"# (videolar + 13 plot + tüm CSV'ler üretilecek)")
        print(f"{'#' * 60}")

        t0 = time.time()
        # make_videos=True -> her konsantrasyon için TÜM çıktılar
        summary, _ = ABM_2D_Model(Mg=mg, M=M_scan, make_videos=True)
        t1 = time.time()

        summary['elapsed_sec'] = t1 - t0
        scan_results.append(summary)
        print(f"\n>>> [Mg]={mg} mM tamamlandi. Sure: {(t1 - t0) / 60:.1f} dakika")

    t_end_all = time.time()
    print(f"\n{'=' * 60}")
    print(f"TUM KOSULAR TAMAMLANDI. Toplam sure: {(t_end_all - t_start_all) / 60:.1f} dakika")
    print(f"{'=' * 60}")

    # --- Özet sonuçları DataFrame'e çevir ve CSV'ye kaydet ---
    df = pd.DataFrame(scan_results)
    csv_out = os.path.join(output_dir, f'MgScan_M{M_scan}_results.csv')
    df.to_csv(csv_out, index=False)
    print(f"\nÖzet tarama sonuclari kaydedildi: {csv_out}")
    print(df[['Mg', 'f', 'reached_tumor', 'total_loops', 'tip_cells_final']])

    # --- Özet Grafik 1: Tümöre ulaşma olasılığı vs [Mg] ---
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(df['Mg'], df['reached_tumor'],
                yerr=df['reached_tumor_std'] / np.sqrt(M_scan),
                marker='o', capsize=4, color='red')
    ax.set_xlabel('Magnezyum konsantrasyonu [Mg²⁺] (mM)')
    ax.set_ylabel('Tümöre ulaşma olasılığı')
    ax.set_title(f'Tümöre Ulaşma vs Magnezyum (M={M_scan})')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(output_dir, f'MgScan_M{M_scan}_ReachedTumor.png')
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {p}")

    # --- Özet Grafik 2: Toplam döngü sayısı vs [Mg] ---
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(df['Mg'], df['total_loops'],
                yerr=df['total_loops_std'] / np.sqrt(M_scan),
                marker='s', capsize=4, color='blue')
    ax.set_xlabel('Magnezyum konsantrasyonu [Mg²⁺] (mM)')
    ax.set_ylabel('Ortalama toplam döngü sayısı')
    ax.set_title(f'Anastomoz Döngüleri vs Magnezyum (M={M_scan})')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(output_dir, f'MgScan_M{M_scan}_TotalLoops.png')
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {p}")

    # --- Özet Grafik 3: Son tip hücre sayısı vs [Mg] ---
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(df['Mg'], df['tip_cells_final'],
                yerr=df['tip_cells_final_std'] / np.sqrt(M_scan),
                marker='^', capsize=4, color='green')
    ax.set_xlabel('Magnezyum konsantrasyonu [Mg²⁺] (mM)')
    ax.set_ylabel('Son zamandaki ortalama tip hücre sayısı')
    ax.set_title(f'Tip Hücre Sayısı vs Magnezyum (M={M_scan})')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(output_dir, f'MgScan_M{M_scan}_TipCells.png')
    plt.savefig(p, dpi=150)
    plt.close()
    print(f"Grafik kaydedildi: {p}")

    print('\n' + '=' * 60)
    print('HER SEY TAMAMLANDI (videolar + plotlar + csvler + ozet)')
    print('=' * 60)