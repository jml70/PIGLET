function print_verbose(obj, varargin)
    % print_verbose Print message if verbose mode is enabled.
    % Inputs:
    %  obj: IncompressibleGP object
    %  varargin: arguments to fprintf
    if obj.verbose
        fprintf(varargin{:});
    end
end