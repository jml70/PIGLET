function rmse = fitSpline(obj, cutoff)
    arguments
        obj     (1,1)   TrackSet
        cutoff  (1,1)   double {mustBePositive} = 0.25*obj.FrameRate;   % equivalent noise bandwidth cutoff frequency for spline filter
    end

    % differentiate tracks using penalised spline fitting
    
    %% differentiate tracks
    sum_of_squares  = 0;
    n_sum           = 0;
    obj.position    = cell(1, obj.nFrames);
    obj.velocity    = cell(1, obj.nFrames);
    obj.acceleration= cell(1, obj.nFrames);
    obj.id          = cell(1, obj.nFrames);

    for n = 1 : obj.nTracks
        %% get track
        track       = obj.tracks(n);
        time        = track.time;
        n_t         = length(time);

        %% fit to subset
        [pos,vel,acc]= sspl(time, track.position, time, cutoff);
        
        %% add to sum of squares residual
        sum_of_squares  = sum_of_squares + sum((track.position - pos).^2, 2);
        n_sum           = n_sum + n_t;

        %% allocate to velocity data in each frame
        for irel = 1 : n_t
            it      = track.timestep(irel);
            obj.position{it}(:, end+1) = pos(:, irel);
            obj.velocity{it}(:, end+1) = vel(:, irel);
            obj.acceleration{it}(:, end+1) = acc(:, irel);
            obj.id{it}(1,end+1) = n;
        end
    end

    %% return RMSE
    rmse = sqrt(sum_of_squares / n_sum);
end