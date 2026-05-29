%% Plot results from the 2nd Data Assimilation Challenge
% Creates separate figures for:
%   1. Mean square velocity error
%   2. Mean square vorticity error
%
% for both:
%   - TwoPulseSummary
%   - FourPulseSummary
%
% Special colours:
%   Linear PIGLET     -> [1, 0, 0.5]
%   Nonlinear PIGLET  -> [0.5, 0, 0.25]

clear; close all; clc;

filename = 'DAChallenge_Results.xlsx';

%% Colours
pigletLinearColor    = [1, 0, 0.5];
pigletNonlinearColor = [0.5, 0.25, 0];

defaultColors = lines(10);

%% Plot all sheets
plotSummarySheet(filename, 'TwoPulseSummary', ...
    pigletLinearColor, pigletNonlinearColor, defaultColors);

plotSummarySheet(filename, 'FourPulseSummary', ...
    pigletLinearColor, pigletNonlinearColor, defaultColors);

%% ========================================================================
% Local function
% ========================================================================

function plotSummarySheet(filename, sheetName, ...
    pigletLinearColor, pigletNonlinearColor, defaultColors)
    font_size = 20;
    %% Read spreadsheet
    raw = readcell(filename, 'Sheet', sheetName);

    % x-axis values
    ppp = cell2mat(raw(1,2:5));

    % Algorithm names
    algorithms = raw(3:end,1);

    % Errors
    velErr  = cell2mat(raw(3:end,2:5));
    vortErr = cell2mat(raw(3:end,6:9));

    nAlg = length(algorithms);

    %% --------------------------------------------------------------------
    % Velocity error figure
    % ---------------------------------------------------------------------

    figure('Color','w');
    hold on;
    grid on;
    box on;

    colorIndex = 1;

    for k = 1:nAlg

        alg = algorithms{k};

        % Select colour
        if contains(upper(alg), 'PIGLET-LINEAR')
            c = pigletLinearColor;

        elseif contains(upper(alg), 'PIGLET-NONLIN')
            c = pigletNonlinearColor;

        else
            c = defaultColors(colorIndex,:);
            colorIndex = colorIndex + 1;

            if colorIndex > size(defaultColors,1)
                colorIndex = 1;
            end
        end

        plot(ppp, velErr(k,:), '-o', ...
            'Color', c, ...
            'LineWidth', 1.8, ...
            'MarkerSize', 7, ...
            'DisplayName', alg);
    end

    set(gca, 'XScale', 'log', 'FontSize', font_size, 'TickLabelInterpreter','latex');
    pbaspect([4/3 1 1]);
    xlabel('ppp', 'Interpreter', 'Latex');
    ylabel('$\langle \Delta u^2 \rangle^{1/2}/U_\infty$', 'Interpreter', 'Latex');

    title([sheetName ' : Velocity Error'], ...
        'Interpreter','none');

    legend('Location','NorthEast','NumColumns',2,'Interpreter','Latex');

    %% --------------------------------------------------------------------
    % Vorticity error figure
    % ---------------------------------------------------------------------

    figure('Color','w');
    hold on;
    grid on;
    box on;

    colorIndex = 1;

    for k = 1:nAlg

        alg = algorithms{k};

        % Select colour
        if contains(upper(alg), 'PIGLET-LINEAR')
            c = pigletLinearColor;

        elseif contains(upper(alg), 'PIGLET-NONLIN')
            c = pigletNonlinearColor;

        else
            c = defaultColors(colorIndex,:);
            colorIndex = colorIndex + 1;

            if colorIndex > size(defaultColors,1)
                colorIndex = 1;
            end
        end

        plot(ppp, vortErr(k,:), '-s', ...
            'Color', c, ...
            'LineWidth', 1.8, ...
            'MarkerSize', 7, ...
            'DisplayName', alg);
    end

    set(gca, 'XScale', 'log', 'FontSize', font_size, 'TickLabelInterpreter', 'latex');
    pbaspect([4/3 1 1]);
    xlabel('ppp', 'Interpreter', 'Latex', 'FontSize', font_size);
    ylabel('$\langle \Delta \omega^2 \rangle^{1/2}H/U_\infty$', 'Interpreter', 'Latex');

    title([sheetName ' : Vorticity Error'], ...
        'Interpreter','none');

    legend('Location','NorthEast','NumColumns',2,'Interpreter','Latex');

end