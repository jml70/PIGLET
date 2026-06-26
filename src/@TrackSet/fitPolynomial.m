function rmse = fitPolynomial(obj, support, order)
    % fitPolynomial - Fit a piecewise polynomial to the tracks to compute position, velocity, and acceleration
    %
    % Syntax: obj.fitPolynomial(support, order)
    %
    % Inputs:
    %   support - Support size for differentiation with Savitzky-Golay filter (must be odd)
    %   order   - Order of polynomial for differentiation with Savitzky-Golay filter
    %
    % Outputs:
    %   rmse    - average RMS residual after fitting
    
    arguments
        obj             (1,1)   TrackSet
        support         (1,1)   double {mustBePositive, mustBeInteger} = 5;  % support size for differentiation with Savitzky-Golay filter
        order           (1,1)   double {mustBeInteger, mustBePositive} = 2; % order of polynomial for differentiation with Savitzky-Golay filter
    end
       
    % Ensure support is odd
    if mod(support, 2) == 0
        error('Support size must be an odd integer.');
    end

    % compute the typical stencil for the filter
    t_stencil           = (-floor(support/2):floor(support/2)) / obj.frameRate;
    [Xstencil, Vstencil, Astencil] = ppstencil(t_stencil, mean(t_stencil), order);
    obj.Xstencil        = Xstencil;
    obj.Vstencil        = Vstencil;
    obj.Astencil        = Astencil;

    % apply piecewise polynomial fit to each track
    obj.position        = cell(1, obj.nFrames);
    obj.velocity        = cell(1, obj.nFrames);
    obj.acceleration    = cell(1, obj.nFrames);
    obj.id              = cell(1, obj.nFrames);
    SSE                 = zeros(3,1); % sum of squares error
    n_samples           = 0;
    for n = 1 : obj.nTracks
        % apply polynomial fit to each track
        time            = obj.tracks(n).time;
        n_t             = obj.tracks(n).length;
        pos_t           = obj.tracks(n).position;
        for tidx = 1 : n_t
            % determine the indices for the stencil
            idx_start   = max(1  , tidx - floor(support/2));
            idx_end     = min(n_t, tidx + floor(support/2));
            idx_stencil = idx_start:idx_end;
            % apply polynomial fit 
            p_x         = polyfit(pos_t(1, idx_stencil), time(idx_stencil), order);
            p_y         = polyfit(pos_t(2, idx_stencil), time(idx_stencil), order);
            p_z         = polyfit(pos_t(3, idx_stencil), time(idx_stencil), order);
            % differentiate the polynomial to get velocity and acceleration
            p_x_dt      = polyder(p_x, 1);
            p_y_dt      = polyder(p_y, 1);
            p_z_dt      = polyder(p_z, 1);
            p_x_dtdt    = polyder(p_x, 2);
            p_y_dtdt    = polyder(p_y, 2);
            p_z_dtdt    = polyder(p_z, 2);
            % evaluate the polynomial and its derivatives at the current time point
            pos         = [polyval(p_x     , time(tidx)); polyval(p_y     , time(tidx)); polyval(p_z     , time(tidx))];
            vel         = [polyval(p_x_dt  , time(tidx)); polyval(p_y_dt  , time(tidx)); polyval(p_z_dt  , time(tidx))];
            acc         = [polyval(p_x_dtdt, time(tidx)); polyval(p_y_dtdt, time(tidx)); polyval(p_z_dtdt, time(tidx))];
            % compute the residuals for RMSE calculation
            SSE         = SSE + (pos - pos_t(:, tidx)).^2;
            n_samples   = n_samples + 1;
            % store the particle properties for this frame
            obj.id{tidx}(:, end+1)          = n;
            obj.position{tidx}(:, end+1)    = pos;
            obj.velocity{tidx}(:, end+1)    = vel;
            obj.acceleration{tidx}(:, end+1)= acc;
        end
    end
    rmse = sqrt(SSE / n_samples);
end